"""
Document loader.

Reads all .docx files in a folder with python-docx, walks paragraphs in
order, groups them by heading, and yields chunks. Each chunk carries:
    - document name (file name without extension, prettified)
    - section heading (the most recent Heading-styled paragraph)
    - text content
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List

from docx import Document
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph


@dataclass
class Chunk:
    """Represents a chunk of text with document and section metadata."""
    document: str
    section: str
    text: str

    @property
    def citation(self) -> str:
        return f"{self.document} — {self.section}"


def _prettify_name(stem: str) -> str:
    """Clean document file names for display.

    Example:
        '01 - Employee Policy Handbook' -> 'Employee Policy Handbook'
    """
    cleaned = stem.strip()
    for sep in (" - ", "_-_", "-"):
        if cleaned[:3].strip().isdigit() and sep in cleaned:
            head, _, tail = cleaned.partition(sep)
            if head.strip().isdigit():
                cleaned = tail.strip()
                break
    return cleaned or stem


def _iter_section_blocks(doc: Document) -> Iterable[tuple[str, str]]:
    """Yield (section_heading, text_block) tuples in true document order.

    Walks the underlying XML body so paragraphs and tables are interleaved
    exactly as they appear, which keeps table contents attached to the
    correct heading (e.g. a PPE list right under the PPE section).
    """
    current_heading = "Introduction"
    body = doc.element.body

    for child in body.iterchildren():
        if child.tag == qn("w:p"):
            para = Paragraph(child, doc)
            text = (para.text or "").strip()
            if not text:
                continue

            style = (para.style.name or "") if para.style else ""
            if style.startswith("Heading") or style.lower() == "title":
                current_heading = text
                continue

            yield current_heading, text

        elif child.tag == qn("w:tbl"):
            table = Table(child, doc)
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells if cell.text and cell.text.strip()]
                if cells:
                    yield current_heading, " | ".join(cells)


def _split_long(text: str, chunk_size: int, overlap: int) -> List[str]:
    """Split long text into overlapping word chunks."""
    words = text.split()
    if len(words) <= chunk_size:
        return [text]

    pieces: List[str] = []
    step = max(1, chunk_size - overlap)

    for start in range(0, len(words), step):
        piece = " ".join(words[start:start + chunk_size])
        if piece:
            pieces.append(piece)
        if start + chunk_size >= len(words):
            break

    return pieces


def load_docx_chunks(
    data_dir: Path, chunk_size: int = 220, overlap: int = 40
) -> List[Chunk]:
    """Load every .docx file in `data_dir` and return a list of chunks."""
    data_dir = Path(data_dir)
    if not data_dir.exists():
        return []

    chunks: List[Chunk] = []

    for path in sorted(data_dir.glob("*.docx")):
        # Skip Word temp/lock files like ~$foo.docx
        if path.name.startswith("~$"):
            continue

        doc = Document(str(path))
        doc_name = _prettify_name(path.stem)

        current_section = "General"
        buffer: List[str] = []

        def flush() -> None:
            if not buffer:
                return

            body = "\n".join(buffer).strip()
            if not body:
                return

            for piece in _split_long(body, chunk_size, overlap):
                chunks.append(
                    Chunk(
                        document=doc_name,
                        section=current_section,
                        text=piece,
                    )
                )
            buffer.clear()

        for heading, para_text in _iter_section_blocks(doc):
            if heading != current_section:
                flush()
                current_section = heading
            buffer.append(para_text)

        flush()

    return chunks