"""Markdown handbook parser and chunking utilities."""
from __future__ import annotations

import re
from dataclasses import dataclass

_CHAPTER_RE = re.compile(r"^##\s+(.+?)\s*$")
_SECTION_RE = re.compile(r"^###\s+([A-Z]\.\d+|\d+\.\d+)\s+(.+?)\s*$")
_ABBR_RE = re.compile(r"^-\s+([A-Za-z0-9&/]+)\s*:\s*(.+)$")


@dataclass(frozen=True)
class SectionChunk:
    """A single handbook section with its chapter metadata."""

    section_id: str
    title: str
    label: str
    chapter_id: str
    chapter_title: str
    chapter_intro: str
    body: str
    is_superseded: bool = False

    @property
    def full_text(self) -> str:
        """Combined text useful for full-context display or fallback matching."""
        if self.chapter_intro:
            return f"{self.label}\n{self.body}\n\n(Chapter context: {self.chapter_intro})"
        return f"{self.label}\n{self.body}"


def parse_handbook(markdown_text: str) -> tuple[list[SectionChunk], dict[str, str]]:
    """Parse a Markdown handbook into section chunks and an abbreviation map.

    Skips the table of contents. Marks Appendix A (or any section/chapter
    explicitly labelled superseded) with ``is_superseded=True`` so current-policy
    retrieval can exclude outdated rules.
    """
    lines = markdown_text.splitlines()
    chunks: list[SectionChunk] = []
    abbreviations: dict[str, str] = {}

    chapter_id = ""
    chapter_title = ""
    chapter_intro_lines: list[str] = []
    in_contents = False

    sec_id = ""
    sec_title = ""
    sec_lines: list[str] = []

    def _flush_section() -> None:
        nonlocal sec_id, sec_title, sec_lines
        if not sec_id:
            return
        body = "\n".join(sec_lines).strip()
        intro = "\n".join(chapter_intro_lines).strip()
        label = f"{sec_id} {sec_title}"
        superseded = (
            chapter_id.upper() == "A"
            or "superseded" in chapter_title.lower()
            or "superseded" in sec_title.lower()
            or sec_id.upper().startswith("A.")
        )
        chunks.append(
            SectionChunk(
                section_id=sec_id,
                title=sec_title,
                label=label,
                chapter_id=chapter_id,
                chapter_title=chapter_title,
                chapter_intro=intro,
                body=body,
                is_superseded=superseded,
            )
        )
        if sec_id.upper().startswith("B.") or "abbreviation" in sec_title.lower():
            for line in sec_lines:
                m = _ABBR_RE.match(line.strip())
                if m:
                    abbr = m.group(1).strip().lower()
                    expansion = re.sub(r"\s*\([^)]*\)\s*\.?$", "", m.group(2)).strip()
                    abbreviations[abbr] = expansion
        sec_id = ""
        sec_title = ""
        sec_lines = []

    for raw in lines:
        chap_m = _CHAPTER_RE.match(raw)
        if chap_m:
            _flush_section()
            heading = chap_m.group(1).strip()
            if heading.lower() == "contents":
                in_contents = True
                chapter_id = ""
                chapter_title = ""
                chapter_intro_lines = []
                continue
            in_contents = False
            num_m = re.match(r"^(\d+)\.\s+(.+)$", heading)
            app_m = re.match(r"^Appendix\s+([A-Z]):\s*(.+)$", heading, re.IGNORECASE)
            if num_m:
                chapter_id, chapter_title = num_m.group(1), num_m.group(2).strip()
            elif app_m:
                chapter_id, chapter_title = app_m.group(1).upper(), app_m.group(2).strip()
            else:
                chapter_id, chapter_title = "", heading
            chapter_intro_lines = []
            continue

        if in_contents:
            continue

        sec_m = _SECTION_RE.match(raw)
        if sec_m:
            _flush_section()
            sec_id = sec_m.group(1).strip()
            sec_title = sec_m.group(2).strip()
            sec_lines = []
            continue

        if sec_id:
            sec_lines.append(raw)
        elif chapter_title:
            chapter_intro_lines.append(raw)

    _flush_section()
    return chunks, abbreviations


def chunk_fixed_size(
    markdown_text: str, words_per_chunk: int = 180, overlap: int = 40
) -> list[dict]:
    """Fixed-size word chunking with overlap (used for research comparison).

    Tracks the most recent ``### X.Y Title`` heading seen before/inside each window.
    """
    words_with_sec: list[tuple[str, str | None]] = []
    current_sec: str | None = None
    for line in markdown_text.splitlines():
        sec_m = _SECTION_RE.match(line)
        if sec_m:
            current_sec = f"{sec_m.group(1).strip()} {sec_m.group(2).strip()}"
        for w in line.split():
            words_with_sec.append((w, current_sec))

    step = max(1, words_per_chunk - overlap)
    out: list[dict] = []
    for start in range(0, len(words_with_sec), step):
        window = words_with_sec[start : start + words_per_chunk]
        if not window:
            break
        text = " ".join(w for w, _ in window)
        secs = [s for _, s in window if s is not None]
        label = secs[0] if secs else None
        out.append({"label": label, "text": text})
    return out
