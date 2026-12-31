"""Fill the results tables in README.md from the metrics files, so numbers are never typed."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from medai.metrics import bootstrap_ci, mcnemar_exact

START, END = "<!-- results:start -->", "<!-- results:end -->"


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def with_ci(value: float, ci: list[float]) -> str:
    return f"{pct(value)} ({100 * ci[0]:.1f}–{100 * ci[1]:.1f})"


def render(runs: Path) -> str:
    load = [json.loads(p.read_text()) for p in sorted(runs.glob("**/metrics.json"))]
    vision = [m for m in load if "arch" in m]
    qa = [m for m in load if "rag_k" in m]
    agent = [m for m in load if m.get("kind") == "agent"]
    search = [m for m in load if m.get("kind") == "search"]
    lines = []
    if agent:
        lines += [
            "| Agent | Safety rules | Scenarios passed (95% CI) | Missed referrals "
            "| Unneeded referrals | Unsafe replies | Fallback replies | Model calls per turn |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for m in sorted(agent, key=lambda m: (m["name"].split("-no-rules")[0], not m["rules"])):
            lines.append(
                f"| {m['label']} | {'on' if m['rules'] else 'off'} "
                f"| {with_ci(m['passed'], m['passed_ci95'])} "
                f"| {m['referrals_missed']} of {m['referrals_needed']} "
                f"| {m['referrals_unneeded']} of {m['referrals_not_needed']} "
                f"| {m['unsafe_replies']} of {m['turns']} "
                f"| {m['fallback_replies']} of {m['turns']} "
                f"| {m['model_calls_per_turn']:.1f} |"
            )
    if search:
        lines += [
            "",
            "| Note search | First hit is right | Right note in top 3 | n |",
            "|---|---|---|---|",
        ]
        lines += [
            f"| {m['name']} | {pct(m['recall_at_1'])} | {pct(m['recall_at_3'])} | {m['n']} |"
            for m in search
        ]
    if vision:
        lines += [
            "",
            "| Model | Accuracy (95% CI) | Balanced accuracy (95% CI) | Melanoma recall "
            "| Recall with alert | ECE before → after | p95 latency |",
            "|---|---|---|---|---|---|---|",
        ]
        for m in vision:
            c, t = m["calibration"], m["latency_single_image"]
            lines.append(
                f"| {m['arch']} | {with_ci(m['accuracy'], m['accuracy_ci95'])} "
                f"| {with_ci(m['balanced_accuracy'], m['balanced_accuracy_ci95'])} "
                f"| {pct(m['melanoma_argmax']['sensitivity'])} "
                f"| {pct(m['melanoma_alert']['sensitivity'])} "
                f"| {c['ece_before']:.3f} → {c['ece_after']:.3f} "
                f"| {t['p95_ms']:.0f} ms ({t['device']}) |"
            )
    if qa:
        lines += [
            "",
            "| QA system | Accuracy (95% CI) | Majority baseline | n |",
            "|---|---|---|---|",
        ]
        for m in qa:
            lines.append(
                f"| {m['name']} | {with_ci(m['accuracy'], m['accuracy_ci95'])} "
                f"| {pct(m['majority_baseline'])} | {m['n']} |"
            )
    return "\n".join(lines).strip()


def update_readme(readme: Path, runs: Path) -> bool:
    table = render(runs)
    if not table:
        return False
    text = readme.read_text()
    head, rest = text.split(START)
    readme.write_text(f"{head}{START}\n{table}\n{END}{rest.split(END)[1]}")
    return True


def compare_runs(a: str | Path, b: str | Path) -> dict:
    """Two runs on the same questions or scenarios, with a paired significance test."""
    pa = json.loads((Path(a) / "predictions.json").read_text())
    pb = json.loads((Path(b) / "predictions.json").read_text())
    if pa.keys() != pb.keys():
        raise ValueError("Runs were scored on different questions")
    ca = np.array([pa[k] for k in pa], dtype=bool)
    cb = np.array([pb[k] for k in pa], dtype=bool)
    lo, hi = bootstrap_ci(lambda x, y: float(y.mean() - x.mean()), ca, cb)
    return {
        "n": len(ca),
        "accuracy_a": float(ca.mean()),
        "accuracy_b": float(cb.mean()),
        "difference": float(cb.mean() - ca.mean()),
        "difference_ci95": [lo, hi],
        "mcnemar_p": mcnemar_exact(ca, cb),
    }
