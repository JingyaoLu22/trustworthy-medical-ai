import os
import pickle

import numpy as np
import pytest
import torch

from medai.config import VisionConfig, load_config
from medai.report import render
from medai.vision.data import DermaDataset, count_shared_images, write_synthetic_npz
from medai.vision.evaluate import evaluate, fit_temperature
from medai.vision.explain import attention_rollout, deletion_test, grad_cam
from medai.vision.models import build_model, head_of, set_backbone_frozen, set_train_mode
from medai.vision.train import backward_in_parts, class_weights, lr_factor, train


@pytest.fixture(scope="session")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("run")
    npz = write_synthetic_npz(root / "data.npz")
    cfg = VisionConfig(
        data_path=str(npz), output_dir=str(root / "runs" / "resnet18"), pretrained=False,
        epochs=2, freeze_epochs=1, batch_size=16, num_workers=0, backbone_lr=1e-3,
    )  # fmt: skip
    ckpt = train(cfg)
    return npz, ckpt, evaluate(ckpt, npz, workers=0)


def test_end_to_end_outputs(trained):
    _, ckpt, metrics = trained
    names = {p.name for p in ckpt.parent.iterdir()}
    assert {"model.pt", "history.csv", "train_run.json", "metrics.json"} <= names
    assert np.array(metrics["confusion_matrix"]).sum() == 70
    assert 0 <= metrics["abstention"]["coverage"] <= 1
    assert "| resnet18 |" in render(ckpt.parent.parent)


def test_frozen_backbone_does_not_move():
    model = build_model("resnet18", 7, pretrained=False)
    set_backbone_frozen(model, True)
    set_train_mode(model, backbone_frozen=True)
    before = {k: v.clone() for k, v in model.state_dict().items() if not k.startswith("fc")}
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.1)
    model(torch.randn(4, 3, 64, 64)).sum().backward()
    opt.step()
    after = model.state_dict()
    assert all(torch.equal(v, after[k]) for k, v in before.items())  # weights and BatchNorm stats
    assert head_of(model).training


def test_class_weights_favour_rare_classes():
    w = class_weights(np.array([0] * 90 + [1] * 10), 2, "inverse")
    assert w[1] / w[0] == pytest.approx(9)
    assert class_weights(np.array([0]), 2, "none") is None


def test_lr_schedule():
    values = [lr_factor(s, 10, 100) for s in range(101)]
    assert values[0] == 0.1 and max(values) == 1.0 and values[-1] == pytest.approx(0)


def test_temperature_recovers_known_scale():
    rng = np.random.default_rng(0)
    z = rng.normal(size=(4000, 5))
    p = np.exp(z) / np.exp(z).sum(1, keepdims=True)
    y = np.array([rng.choice(5, p=q) for q in p])
    assert fit_temperature(3 * z, y) == pytest.approx(3, rel=0.15)


def test_shared_image_check(tmp_path):
    path = write_synthetic_npz(tmp_path / "a.npz")
    assert count_shared_images(path) == {"train_val": 0, "train_test": 0, "val_test": 0}
    arrays = dict(np.load(path))
    arrays["test_images"][0] = arrays["train_images"][0]
    np.savez(path, **arrays)
    assert count_shared_images(path)["train_test"] == 1


def test_augmentation_is_train_only(tmp_path):
    path = write_synthetic_npz(tmp_path / "a.npz")
    clean = DermaDataset(path, "val")
    assert torch.equal(clean[0][0], clean[0][0])


def test_grad_cam():
    model = build_model("resnet18", 7, pretrained=False).eval()
    x = torch.randn(2, 3, 224, 224)
    heat = grad_cam(model, x)
    assert heat.shape == (2, 224, 224) and 0 <= heat.min() and heat.max() <= 1 + 1e-5
    assert not model.layer4[-1]._forward_hooks  # hooks are cleaned up
    # A batch must give the same map as one image at a time.
    assert torch.allclose(heat[1], grad_cam(model, x[1:])[0], atol=1e-3)
    assert deletion_test(model, x, heat)["n"] == 2


def test_attention_rollout_leaves_model_unchanged():
    model = build_model("vit_b_16", 7, pretrained=False).eval()
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        before = model(x)
    heat = attention_rollout(model, x)
    assert heat.shape == (2, 224, 224) and torch.isfinite(heat).all()
    with torch.no_grad():
        assert torch.allclose(before, model(x), atol=1e-5)


def test_config_rejects_typos(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("learning_rat: 1")
    with pytest.raises(ValueError, match="learning_rat"):
        load_config(VisionConfig, p)


@pytest.mark.parametrize("name", ["vision_resnet18", "vision_vit_b16"])
def test_shipped_configs_load(name):
    load_config(VisionConfig, f"configs/{name}.yaml")


def test_dataset_can_be_sent_to_a_worker_without_its_images(tmp_path):
    """macOS starts workers from a pickled dataset, and the real one holds a gigabyte."""
    ds = DermaDataset(write_synthetic_npz(tmp_path / "data.npz", n=70, size=32), "train")
    sent = pickle.dumps(ds)
    assert len(sent) < ds.images.nbytes / 10
    again = pickle.loads(sent)
    assert torch.equal(again[3][0], ds[3][0]) and again[3][1] == ds[3][1]


def test_dataset_notices_a_new_download(tmp_path):
    path = write_synthetic_npz(tmp_path / "data.npz", n=7, seed=0)
    before = DermaDataset(path, "train").images.copy()
    write_synthetic_npz(path, n=14, seed=1)
    later = path.stat().st_mtime + 5
    os.utime(path, (later, later))
    assert len(DermaDataset(path, "train").images) == 14 and len(before) == 7


@pytest.mark.parametrize("weighted", [True, False])
def test_working_in_parts_gives_the_same_gradients(weighted):
    x, y = torch.randn(10, 5), torch.tensor([0, 1, 2, 2, 2, 0, 1, 1, 2, 0])
    weight = torch.tensor([0.5, 1.0, 3.0]) if weighted else None
    summed = torch.nn.CrossEntropyLoss(weight=weight, reduction="sum")
    model, off = torch.nn.Linear(5, 3), torch.amp.GradScaler("cuda", enabled=False)
    expected = torch.nn.CrossEntropyLoss(weight=weight)(model(x), y)
    expected_grad = torch.autograd.grad(expected, model.weight)[0]
    for size in (10, 4, 1):
        model.zero_grad()
        loss = backward_in_parts(model, summed, x, y, size, off, amp=False)
        assert torch.allclose(loss, expected) and torch.allclose(model.weight.grad, expected_grad)


def test_batchnorm_models_refuse_to_work_in_parts(tmp_path):
    data = write_synthetic_npz(tmp_path / "data.npz", n=7)
    cfg = VisionConfig(
        data_path=str(data), output_dir=str(tmp_path), pretrained=False, micro_batch=2
    )
    with pytest.raises(ValueError, match="BatchNorm"):
        train(cfg)
