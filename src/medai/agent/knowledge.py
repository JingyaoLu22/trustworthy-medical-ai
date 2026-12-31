"""The curated notes that the agent may quote, and search over them."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from medai.qa.retrieval import Retriever, Words, stemmed_words

NOTES = Path(__file__).parent / "notes"


@dataclass(frozen=True)
class Note:
    id: str  # e.g. "melanoma/warning-signs"
    title: str
    text: str
    sources: tuple[str, ...]


def load_notes(folder: Path = NOTES) -> list[Note]:
    """One Markdown file per topic. Each `## ` section is one note and must name its sources."""
    notes = []
    for path in sorted(folder.glob("*.md")):
        intro, *sections = re.split(r"^## ", path.read_text(encoding="utf-8"), flags=re.M)
        topic = intro.strip().removeprefix("# ")
        for section in sections:
            heading, _, body = section.partition("\n")
            sources = tuple(re.findall(r"^Source: (https://\S+)$", body, flags=re.M))
            lines = [x for x in body.splitlines() if x.strip() and not x.startswith("Source: ")]
            if not sources or not lines:
                raise ValueError(f"{path.name}, section {heading!r}: needs text and a Source line")
            slug = re.sub(r"[^a-z0-9]+", "-", heading.lower()).strip("-")
            notes.append(
                Note(f"{path.stem}/{slug}", f"{topic}: {heading}", " ".join(lines), sources)
            )
    return notes


class NoteIndex:
    def __init__(self, notes: list[Note] | None = None, words: Words = stemmed_words):
        self.notes = load_notes() if notes is None else notes
        docs = [f"{n.title}. {n.text}" for n in self.notes]
        self.retriever = Retriever(docs, words=words)

    def search(self, query: str, k: int = 3) -> list[Note]:
        return [self.notes[i] for i in self.retriever.rank(query, k)]
