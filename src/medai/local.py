"""Train and evaluate every model on this computer, one after the other: `medai run-all`.

Every command leaves a result file, and a command whose file exists is skipped. A run that was
interrupted, or that lacked something, therefore continues where it stopped.
"""

from __future__ import annotations

import os
import shlex
import shutil
import socket
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass
from importlib.util import find_spec
from pathlib import Path

GEMMA = "google/gemma-3-270m-it"
LLM_OPTIONS = '{"reasoning": false, "num_ctx": 8192}'
INSTALL = 'Run: pip install -c constraints.txt -e ".[train,dense,ollama]"'


@dataclass(frozen=True)
class Step:
    title: str
    commands: tuple[tuple[str, str | None], ...]  # a command and the file that it leaves, if any
    missing: Callable[[], str | None]  # what the person has to do first, or None


def memory_gb() -> float:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except (AttributeError, ValueError, OSError):
        return 16.0


def _needs(*packages: str) -> str | None:
    return None if all(find_spec(p) for p in packages) else INSTALL


def _needs_ollama() -> str | None:
    if not shutil.which("ollama"):
        return "Install Ollama from https://ollama.com and open it once."
    try:
        socket.create_connection(("127.0.0.1", 11434), timeout=3).close()
    except OSError:
        return "Open the Ollama app, or run `ollama serve` in a second terminal."
    return _needs("langchain_ollama")


def _needs_gemma() -> str | None:
    if todo := _needs("peft", "datasets", "sentence_transformers"):
        return todo
    from huggingface_hub import auth_check
    from huggingface_hub.errors import HfHubHTTPError

    try:
        auth_check(GEMMA)
    except HfHubHTTPError:  # not logged in, or the licence was not accepted
        return f"Accept the licence at https://huggingface.co/{GEMMA}, then run: hf auth login"
    except Exception as e:  # without a connection, training would fail later and less clearly
        return f"Hugging Face cannot be reached ({type(e).__name__})."
    return None


def _classifier(title: str, config: str, out: str) -> Step:
    model = f"--checkpoint {out}/model.pt"
    return Step(
        title,
        (
            ("medai vision-download", None),  # checks the file and returns if it is complete
            (f"medai vision-train --config {config}", f"{out}/train_run.json"),
            (f"medai vision-eval {model}", f"{out}/metrics.json"),
            (f"medai vision-explain {model}", f"{out}/explain.json"),
        ),
        lambda: _needs("medmnist"),
    )


def plan(llm: str) -> dict[str, Step]:
    name = llm.replace(":", "-")
    label = llm.replace("qwen3:", "Qwen3 ").replace("b", "B")
    agent = (
        f"medai agent-eval --llm ollama:{llm} --llm-options '{LLM_OPTIONS}' "
        f"--name {name} --label '{label}' --concurrency 1"
    )
    qa = "--config configs/qa_gemma_lora.yaml"
    return {
        "resnet18": _classifier(
            "ResNet-18, the photo classifier", "configs/vision_resnet18.yaml", "runs/resnet18"
        ),
        "agent": Step(
            f"The agent with {label}",
            (
                (f"ollama pull {llm}", None),
                (agent, f"runs/agent/{name}/metrics.json"),
                (f"{agent} --no-rules", f"runs/agent/{name}-no-rules/metrics.json"),
            ),
            _needs_ollama,
        ),
        "vit": _classifier(
            "ViT-B/16, the larger classifier", "configs/vision_vit_b16.yaml", "runs/vit_b_16"
        ),
        "lora": Step(
            "Gemma with LoRA and retrieval",
            (
                (f"medai qa-train {qa}", "runs/gemma_lora/train_run.json"),
                (f"medai qa-eval {qa} --name base", "runs/qa/base/metrics.json"),
                (
                    f"medai qa-eval {qa} --name base-rag --rag 3 --dense",
                    "runs/qa/base-rag/metrics.json",
                ),
                (
                    f"medai qa-eval {qa} --name lora --model runs/gemma_lora/adapter",
                    "runs/qa/lora/metrics.json",
                ),
            ),
            _needs_gemma,
        ),
    }


def _run(command: str) -> bool:
    """Run one command in its own process, so that it gives all its memory back at the end."""
    print(f"\n$ {command}", flush=True)
    words = shlex.split(command)
    if words[0] == "medai":
        words[:1] = [sys.executable, "-m", "medai.cli"]
    return subprocess.run(words).returncode == 0


def run_step(step: Step) -> str:
    todo = [(c, file) for c, file in step.commands if not (file and Path(file).exists())]
    if not any(file for _, file in todo):
        return "already done"
    if missing := step.missing():
        return f"not started. {missing}"
    return "done" if all(_run(command) for command, _ in todo) else "FAILED, see the messages above"


def app_command(llm: str) -> str:
    """How to open the app with the models that are ready."""
    parts = []
    if Path("runs/resnet18/metrics.json").exists():
        parts.append("MEDAI_CHECKPOINT=runs/resnet18/model.pt")
    if Path(f"runs/agent/{llm.replace(':', '-')}/metrics.json").exists():
        parts.append(f"MEDAI_LLM=ollama:{llm} MEDAI_LLM_OPTIONS='{LLM_OPTIONS}'")
    return " ".join(
        [*parts, "medai serve", *([] if "MEDAI_CHECKPOINT" in str(parts) else ["--demo"])]
    )


def run_all(names: list[str], llm: str | None = None) -> bool:
    """Run the named steps, or all of them. One step that fails does not stop the others."""
    llm = llm or ("qwen3:8b" if memory_gb() > 15 else "qwen3:4b")
    steps = plan(llm)
    if unknown := set(names) - steps.keys():
        raise SystemExit(f"Unknown step {sorted(unknown)}. Choose from {list(steps)}.")
    if shutil.which("caffeinate"):  # keeps a Mac awake for as long as this process lives
        subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
    chosen = {name: steps[name] for name in names or steps}
    outcome = {}
    for i, (name, step) in enumerate(chosen.items(), 1):
        print(f"\n=== {i} of {len(chosen)}: {step.title}", flush=True)
        outcome[name] = run_step(step)
        print(f"=== {name}: {outcome[name]}", flush=True)
    _run("medai report")
    print("\nSummary")
    for name, result in outcome.items():
        print(f"  {name}: {result}")
    print(f"\nOpen the app with your own models:\n  {app_command(llm)}")
    return all(result in ("done", "already done") for result in outcome.values())
