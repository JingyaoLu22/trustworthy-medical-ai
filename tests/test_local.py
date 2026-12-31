import shlex
import shutil
from pathlib import Path

import pytest

from medai import cli, local


@pytest.fixture
def ran(monkeypatch, tmp_path):
    """An empty folder where commands are recorded and leave their result file, but do no work."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(local, "memory_gb", lambda: 16)
    monkeypatch.setattr(shutil, "which", lambda _: None)
    for check in ("_needs", "_needs_ollama", "_needs_gemma"):
        monkeypatch.setattr(local, check, lambda *_: None)
    commands: list[str] = []

    def run(command: str) -> bool:
        commands.append(command)
        for step in local.plan("qwen3:8b").values():
            for known, file in step.commands:
                if known == command and file:
                    Path(file).parent.mkdir(parents=True, exist_ok=True)
                    Path(file).touch()
        return True

    monkeypatch.setattr(local, "_run", run)
    return commands


def test_run_all_does_every_step_once(ran, capsys):
    assert local.run_all([])
    expected = [c for step in local.plan("qwen3:8b").values() for c, _ in step.commands]
    assert ran == [*expected, "medai report"]
    ran.clear()
    assert local.run_all([])
    assert ran == ["medai report"]
    assert "lora: already done" in capsys.readouterr().out


def test_an_interrupted_step_continues_where_it_stopped(ran):
    Path("runs/resnet18").mkdir(parents=True)
    Path("runs/resnet18/train_run.json").touch()
    assert local.run_all(["resnet18"])
    assert [shlex.split(c)[1] for c in ran] == [
        "vision-download", "vision-eval", "vision-explain", "report",
    ]  # fmt: skip


def test_one_failure_does_not_stop_the_other_steps(ran, monkeypatch, capsys):
    record = local._run
    monkeypatch.setattr(local, "_run", lambda c: "vision-train" not in c and record(c))
    assert not local.run_all(["resnet18", "lora"])
    out = capsys.readouterr().out
    assert "resnet18: FAILED" in out and "lora: done" in out
    assert not any("vision-eval" in c for c in ran)  # no point in evaluating what was not trained


def test_a_missing_program_is_explained_and_skipped(ran, monkeypatch, capsys):
    monkeypatch.setattr(local, "_needs_ollama", lambda: "Install Ollama.")
    assert not local.run_all(["agent", "vit"])
    out = capsys.readouterr().out
    assert "agent: not started. Install Ollama." in out and "vit: done" in out
    assert not any("agent-eval" in c for c in ran)


def test_ollama_is_checked_for_real(monkeypatch):
    monkeypatch.setattr(shutil, "which", lambda _: None)
    assert "Install Ollama" in local._needs_ollama()


def test_a_small_computer_gets_the_small_model(ran, monkeypatch, capsys):
    monkeypatch.setattr(local, "memory_gb", lambda: 8)
    local.run_all(["agent"])
    assert any("ollama:qwen3:4b" in c and "--label 'Qwen3 4B'" in c for c in ran)


def test_unknown_steps_are_refused(ran):
    with pytest.raises(SystemExit, match="resnet18"):
        local.run_all(["resnet"])


def test_every_planned_command_is_valid(monkeypatch):
    called = []
    for name in ("vision_download", "vision_train", "vision_eval", "vision_explain", "agent_eval",
                 "qa_train", "qa_eval"):  # fmt: skip
        monkeypatch.setattr(cli, name, called.append)
    commands = [c for step in local.plan("qwen3:8b").values() for c, _ in step.commands]
    medai = [shlex.split(c)[1:] for c in commands if c.startswith("medai ")]
    for words in medai:
        cli.main(words)
        assert all(Path(w).exists() for w in words if w.startswith("configs/"))
    assert len(called) == len(medai) == 14


def test_the_app_is_opened_with_the_models_that_are_ready(ran):
    assert local.app_command("qwen3:8b") == "medai serve --demo"
    local.run_all(["resnet18", "agent"])
    command = local.app_command("qwen3:8b")
    assert "MEDAI_CHECKPOINT=runs/resnet18/model.pt" in command
    assert "MEDAI_LLM=ollama:qwen3:8b" in command and command.endswith("medai serve")
