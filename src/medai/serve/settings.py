from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class Settings:
    llm: str = "offline"  # or provider:model, e.g. ollama:qwen3:8b
    llm_options: dict[str, Any] = field(default_factory=dict)
    checkpoint: str | None = None  # without one, photos cannot be analysed
    demo: bool = False  # then every photo gets the same made-up result (`medai serve --demo`)
    data_dir: Path | None = None  # without one, everything is forgotten on restart
    turns_per_minute: int = 20
    turns_per_day: int = 500  # caps the bill of a public demo

    @classmethod
    def from_env(cls) -> Settings:
        env = os.environ.get
        return cls(
            llm=env("MEDAI_LLM", cls.llm),
            llm_options=json.loads(env("MEDAI_LLM_OPTIONS", "{}")),
            checkpoint=env("MEDAI_CHECKPOINT") or None,
            data_dir=Path(d) if (d := env("MEDAI_DATA_DIR")) else None,
            turns_per_minute=int(env("MEDAI_TURNS_PER_MINUTE", cls.turns_per_minute)),
            turns_per_day=int(env("MEDAI_TURNS_PER_DAY", cls.turns_per_day)),
        )
