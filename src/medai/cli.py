from __future__ import annotations

import argparse
import json
import logging
from dataclasses import replace
from pathlib import Path

from medai.config import QAConfig, VisionConfig, load_config


def _print(result: dict) -> None:
    print(json.dumps(result, indent=2))


def vision_download(args) -> None:
    from medmnist import DermaMNIST

    Path(args.dir).mkdir(parents=True, exist_ok=True)
    DermaMNIST(split="test", download=True, size=224, root=args.dir)


def vision_check(args) -> None:
    from medai.vision.data import count_shared_images

    _print(count_shared_images(args.data))


def vision_train(args) -> None:
    from medai.vision.train import train

    print(train(load_config(VisionConfig, args.config)))


def vision_eval(args) -> None:
    from medai.vision.evaluate import evaluate

    _print(evaluate(args.checkpoint, args.data, workers=args.workers))


def vision_explain(args) -> None:
    import torch

    from medai.utils import pick_device, write_json
    from medai.vision.data import DermaDataset
    from medai.vision.explain import deletion_test, explain
    from medai.vision.models import load_checkpoint

    device = pick_device()
    model, _ = load_checkpoint(args.checkpoint, device)
    ds = DermaDataset(args.data, "test")
    pick = torch.randperm(len(ds), generator=torch.Generator().manual_seed(0))[: args.n]
    parts = []
    for chunk in pick.split(16):
        x = torch.stack([ds[int(i)][0] for i in chunk]).to(device)
        parts.append(deletion_test(model, x, explain(model, x)))
    n = sum(p["n"] for p in parts)
    keys = [k for k in parts[0] if k != "n"]
    result = {"n": n} | {k: sum(p[k] * p["n"] for p in parts) / n for k in keys}
    write_json(Path(args.checkpoint).parent / "explain.json", result)
    _print(result)


def qa_train(args) -> None:
    from medai.qa.model import run_training

    print(run_training(load_config(QAConfig, args.config)))


def qa_eval(args) -> None:
    from medai.qa.model import run_evaluation

    cfg = load_config(QAConfig, args.config)
    _print(run_evaluation(cfg, args.model or cfg.model_name, args.name, args.rag, args.dense))


def compare(args) -> None:
    from medai.report import compare_runs

    _print(compare_runs(args.a, args.b))


def notes_eval(args) -> None:
    from medai.agent.evals import evaluate_search
    from medai.qa.retrieval import plain_words, stemmed_words
    from medai.utils import write_json

    for name, words in (("BM25", plain_words), ("BM25 with stemming", stemmed_words)):
        result = {"name": name} | evaluate_search(args.questions, words)
        write_json(Path("runs/search") / name.lower().replace(" ", "-") / "metrics.json", result)
        _print(result)


def agent_eval(args) -> None:
    import asyncio

    from medai.agent import evals
    from medai.agent.llm import load_llm
    from medai.agent.tracing import setup_tracing

    setup_tracing()
    summary, runs = asyncio.run(
        evals.evaluate(
            evals.load_scenarios(args.scenarios),
            load_llm(args.llm, json.loads(args.llm_options)),
            args.llm,
            rules=not args.no_rules,
            repeats=args.repeats,
            concurrency=args.concurrency,
        )
    )
    name = f"{args.name}-no-rules" if args.no_rules else args.name
    evals.save(
        Path("runs/agent") / name, summary, runs, name=name, label=args.label or args.name,
        llm=args.llm, rules=not args.no_rules, repeats=args.repeats,
    )  # fmt: skip
    _print(summary)
    print("\nFailed checks:", *evals.failures(runs), sep="\n")
    if args.max_missed_referrals is not None:
        if summary["referrals_missed"] > args.max_missed_referrals:
            raise SystemExit(f"FAILED: {summary['referrals_missed']} missed referrals")
        if summary["passed"] < args.min_passed:
            raise SystemExit(f"FAILED: only {summary['passed']:.0%} of the scenarios passed")


def mcp(args) -> None:
    from medai.agent.knowledge import NoteIndex
    from medai.agent.mcp_server import build_server

    classify = None
    if args.checkpoint:
        from medai.vision.predict import Predictor, read_image

        predictor = Predictor(args.checkpoint)

        def classify(path: Path) -> dict:
            return predictor(read_image(path.read_bytes())).finding()

    build_server(NoteIndex(), classify, Path(args.photos)).run()


def report(args) -> None:
    from medai.report import update_readme

    done = update_readme(Path(args.readme), Path(args.runs))
    print("README updated" if done else "No metrics.json found; README unchanged")


def run_all(args) -> None:
    from medai.local import run_all

    if not run_all(args.steps, args.llm):
        raise SystemExit(1)


def serve(args) -> None:
    import uvicorn

    from medai.serve.api import create_app
    from medai.serve.settings import Settings

    app = create_app(replace(Settings.from_env(), demo=args.demo))
    uvicorn.run(app, host=args.host, port=args.port)


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    parser = argparse.ArgumentParser(prog="medai")
    sub = parser.add_subparsers(required=True)

    def command(name, fn, *arguments):
        p = sub.add_parser(name)
        p.set_defaults(fn=fn)
        for flags, kwargs in arguments:
            p.add_argument(flags, **kwargs)

    npz = ("--data", {"default": "data/dermamnist_224.npz"})
    ckpt = ("--checkpoint", {"required": True})
    config = ("--config", {"required": True})
    command("vision-download", vision_download, ("--dir", {"default": "data"}))
    command("vision-check", vision_check, npz)
    command("vision-train", vision_train, config)
    command("vision-eval", vision_eval, ckpt, npz, ("--workers", {"type": int, "default": 2}))
    command("vision-explain", vision_explain, ckpt, npz, ("--n", {"type": int, "default": 200}))
    command("qa-train", qa_train, config)
    command(
        "qa-eval",
        qa_eval,
        config,
        ("--name", {"required": True}),
        ("--model", {"default": None, "help": "adapter directory; default is the base model"}),
        ("--rag", {"type": int, "default": 0, "help": "passages to retrieve per question"}),
        ("--dense", {"action": "store_true", "help": "add dense retrieval to BM25"}),
    )
    command("compare", compare, ("a", {}), ("b", {}))
    command("notes-eval", notes_eval, ("--questions", {"default": "evals/retrieval.yaml"}))
    command(
        "agent-eval",
        agent_eval,
        ("--llm", {"default": "offline", "help": "provider:model, e.g. ollama:qwen3:8b"}),
        ("--llm-options", {"default": "{}", "help": "JSON, passed to the LangChain model"}),
        ("--name", {"required": True, "help": "folder under runs/agent"}),
        ("--label", {"default": None, "help": "name in the results table"}),
        ("--scenarios", {"default": "evals/scenarios.yaml"}),
        ("--no-rules", {"action": "store_true", "help": "switch the safety rules off"}),
        ("--repeats", {"type": int, "default": 1}),
        ("--concurrency", {"type": int, "default": 4}),
        ("--max-missed-referrals", {"type": int, "default": None, "help": "fail above this"}),
        ("--min-passed", {"type": float, "default": 0.0, "help": "fail below this share"}),
    )
    command(
        "mcp",
        mcp,
        ("--checkpoint", {"default": None}),
        ("--photos", {"default": ".", "help": "the only folder that classify_lesion may read"}),
    )
    command(
        "report", report, ("--readme", {"default": "README.md"}), ("--runs", {"default": "runs"})
    )
    command(
        "run-all",
        run_all,
        ("steps", {"nargs": "*", "help": "resnet18, agent, vit, lora; default is all of them"}),
        ("--llm", {"default": None, "help": "Ollama model; default is qwen3:8b or qwen3:4b"}),
    )
    command(
        "serve",
        serve,
        ("--host", {"default": "127.0.0.1"}),
        ("--port", {"type": int, "default": 8000}),
        ("--demo", {"action": "store_true", "help": "show a made-up result for every photo"}),
    )
    args = parser.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
