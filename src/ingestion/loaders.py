"""
Phase 1.1 — Multi-format document loader.

Accepts markdown, text, HTML, and PDF files. Normalizes everything into
clean plaintext with metadata (source file, section heading, page number).
"""
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

import markdown as md_lib
from bs4 import BeautifulSoup


@dataclass
class LoadedDocument:
    """A normalized document ready for chunking."""
    source: str                     # file path / name
    text: str                       # clean plaintext
    doc_type: str                   # "markdown" | "text" | "html" | "pdf"
    metadata: dict = field(default_factory=dict)


def _load_markdown(path: Path) -> LoadedDocument:
    raw = path.read_text(encoding="utf-8", errors="ignore")
    html = md_lib.markdown(raw)
    text = BeautifulSoup(html, "html.parser").get_text()
    return LoadedDocument(
        source=str(path),
        text=text.strip(),
        doc_type="markdown",
        metadata={"raw_markdown": raw},
    )


def _load_text(path: Path) -> LoadedDocument:
    raw = path.read_text(encoding="utf-8", errors="ignore")
    return LoadedDocument(source=str(path), text=raw.strip(), doc_type="text", metadata={})


def _load_html(path: Path) -> LoadedDocument:
    raw = path.read_text(encoding="utf-8", errors="ignore")
    soup = BeautifulSoup(raw, "html.parser")
    text = soup.get_text(separator="\n")
    title = soup.title.string if soup.title else None
    return LoadedDocument(
        source=str(path),
        text=text.strip(),
        doc_type="html",
        metadata={"title": title},
    )


def _load_pdf(path: Path) -> LoadedDocument:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages_text = []
    for i, page in enumerate(reader.pages):
        page_text = page.extract_text() or ""
        pages_text.append(f"[page {i + 1}]\n{page_text}")
    full_text = "\n\n".join(pages_text)
    return LoadedDocument(
        source=str(path),
        text=full_text.strip(),
        doc_type="pdf",
        metadata={"num_pages": len(reader.pages)},
    )


_LOADERS = {
    ".md": _load_markdown,
    ".markdown": _load_markdown,
    ".txt": _load_text,
    ".html": _load_html,
    ".htm": _load_html,
    ".pdf": _load_pdf,
}


def load_document(path: str) -> Optional[LoadedDocument]:
    """Load a single file, dispatching on extension. Returns None if unsupported."""
    p = Path(path)
    loader = _LOADERS.get(p.suffix.lower())
    if loader is None:
        return None
    return loader(p)


def load_directory(directory: str) -> List[LoadedDocument]:
    """Load every supported file in a directory (recursively)."""
    docs = []
    for root, _, files in os.walk(directory):
        for fname in files:
            full_path = Path(root) / fname
            if full_path.suffix.lower() in _LOADERS:
                loaded = load_document(str(full_path))
                if loaded is not None and loaded.text:
                    docs.append(loaded)
    return docs
