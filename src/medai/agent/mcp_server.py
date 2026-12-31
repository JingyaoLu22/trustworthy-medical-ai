"""The read-only tools over the Model Context Protocol, so other assistants can use them.

Referrals are left out on purpose. They have an effect, and another client cannot be trusted to ask
the person first.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from mcp.server import MCPServer
from pydantic import BaseModel

from medai import __version__
from medai.agent.knowledge import NoteIndex
from medai.agent.tools import describe


class NoteOut(BaseModel):
    title: str
    text: str
    sources: list[str]


class PhotoResult(BaseModel):
    result: str
    melanoma_alert: bool
    is_diagnosis: bool = False


def build_server(
    notes: NoteIndex, classify: Callable[[Path], dict] | None = None, photo_dir: Path | None = None
) -> MCPServer:
    server = MCPServer(
        "medai",
        version=__version__,
        instructions=(
            "Curated notes about skin spots, each with its sources, and a research classifier. "
            "Cite the sources. Never present a result as a diagnosis."
        ),
    )

    @server.tool()
    def search_notes(query: str) -> list[NoteOut]:
        """Search the curated skin notes. Use English words. Returns up to three notes."""
        found = notes.search(query)
        return [NoteOut(title=n.title, text=n.text, sources=list(n.sources)) for n in found]

    if classify and photo_dir:
        root = photo_dir.resolve()

        @server.tool()
        def classify_lesion(filename: str) -> PhotoResult:
            """Classify a dermatoscopic PNG or JPEG in the shared photo folder. Not a diagnosis."""
            path = (root / filename).resolve()
            if not path.is_relative_to(root) or not path.is_file():
                raise ValueError(f"There is no photo {filename!r} in the shared folder.")
            return PhotoResult(**describe(classify(path)))

    return server
