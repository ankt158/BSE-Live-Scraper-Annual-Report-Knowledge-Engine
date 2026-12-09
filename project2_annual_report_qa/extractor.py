from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF

logger = logging.getLogger(__name__)


@dataclass
class ExtractedBlock:
    page_number: int
    block_type: str  # "text" | "table"
    content: str
    section: str
    y0: float


@dataclass
class ExtractedDocument:
    filename: str
    page_count: int
    blocks: list[ExtractedBlock] = field(default_factory=list)
    low_text_pages: list[int] = field(default_factory=list)

    @property
    def table_count(self) -> int:
        return sum(1 for b in self.blocks if b.block_type == "table")


_SECTION_KEYWORDS = (
    "balance sheet",
    "statement of profit and loss",
    "profit & loss",
    "cash flow statement",
    "statement of cash flows",
    "statement of changes in equity",
    "notes to the financial statements",
    "notes to accounts",
    "independent auditor",
    "board's report",
    "directors' report",
    "management discussion and analysis",
    "corporate governance",
    "financial highlights",
    "consolidated",
    "standalone",
)


def _clean_cell(value: str | None) -> str:
    if not value:
        return ""
    return re.sub(r"\s+", " ", value).replace("|", "\\|").strip()


def _table_to_markdown(rows: list[list[str | None]]) -> str:
    cleaned_rows = [[_clean_cell(cell) for cell in row] for row in rows]
    cleaned_rows = [row for row in cleaned_rows if any(cell for cell in row)]
    if not cleaned_rows:
        return ""

    col_count = max(len(row) for row in cleaned_rows)
    if col_count < 2:
        return ""
    normalized = [row + [""] * (col_count - len(row)) for row in cleaned_rows]

    header = normalized[0]
    separator = ["---"] * col_count
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(separator) + " |",
    ]
    for row in normalized[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


_TABULAR_VALUE_RE = re.compile(
    r"^(?:[-—–]+|nil|n\.?a\.?|\(?[₹$€£]?\s*\d[\d,]*(?:\.\d+)?%?\)?|(?:fy|q[1-4])\s*\d{2,4}(?:[-/]\d{2,4})?|\d{4}[-/]\d{2,4})$",
    re.IGNORECASE,
)


def _looks_tabular_value(text: str) -> bool:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned or len(cleaned) > 28:
        return False
    if _TABULAR_VALUE_RE.match(cleaned):
        return True
    digits = sum(ch.isdigit() for ch in cleaned)
    letters = sum(ch.isalpha() for ch in cleaned)
    return digits >= 2 and digits >= letters


@dataclass
class _VisualLine:
    y0: float
    y1: float
    x0: float
    x1: float
    segments: list[tuple[float, float, str]]

    @property
    def y_mid(self) -> float:
        return (self.y0 + self.y1) / 2.0

    @property
    def is_multi_col(self) -> bool:
        return len(self.segments) >= 2

    @property
    def has_tabular_value(self) -> bool:
        return any(_looks_tabular_value(seg_text) for _, _, seg_text in self.segments)


def _group_words_into_lines(
    words: list[tuple[float, float, float, float, str, int, int, int]],
    existing_table_rects: list[fitz.Rect],
) -> list[_VisualLine]:
    filtered = []
    for x0, y0, x1, y1, word, *_ in words:
        w_rect = fitz.Rect(x0, y0, x1, y1)
        if any(_rect_overlap_ratio(w_rect, t_rect) > 0.5 for t_rect in existing_table_rects):
            continue
        filtered.append((x0, y0, x1, y1, word))

    if not filtered:
        return []

    filtered.sort(key=lambda w: ((w[1] + w[3]) / 2.0, w[0]))

    raw_lines: list[list[tuple[float, float, float, float, str]]] = []
    current_line: list[tuple[float, float, float, float, str]] = []
    current_y_mid = 0.0

    for item in filtered:
        y_mid = (item[1] + item[3]) / 2.0
        if not current_line or abs(y_mid - current_y_mid) <= 3.5:
            current_line.append(item)
            current_y_mid = sum((w[1] + w[3]) / 2.0 for w in current_line) / len(current_line)
        else:
            raw_lines.append(current_line)
            current_line = [item]
            current_y_mid = y_mid
    if current_line:
        raw_lines.append(current_line)

    visual_lines: list[_VisualLine] = []
    for line_words in raw_lines:
        line_words.sort(key=lambda w: w[0])
        segments: list[tuple[float, float, str]] = []
        seg_x0, seg_x1, seg_parts = line_words[0][0], line_words[0][2], [line_words[0][4]]

        for x0, _y0, x1, _y1, word in line_words[1:]:
            if x0 - seg_x1 <= 12.0:
                seg_parts.append(word)
                seg_x1 = max(seg_x1, x1)
            else:
                segments.append((seg_x0, seg_x1, " ".join(seg_parts)))
                seg_x0, seg_x1, seg_parts = x0, x1, [word]
        segments.append((seg_x0, seg_x1, " ".join(seg_parts)))

        visual_lines.append(
            _VisualLine(
                y0=min(w[1] for w in line_words),
                y1=max(w[3] for w in line_words),
                x0=min(w[0] for w in line_words),
                x1=max(w[2] for w in line_words),
                segments=segments,
            )
        )

    return visual_lines


def _build_table_from_visual_lines(
    region: list[_VisualLine],
) -> tuple[fitz.Rect, str] | None:
    multi_lines = [idx for idx, line in enumerate(region) if line.is_multi_col]
    if len(region) < 3 or len(multi_lines) < 2:
        return None
    if sum(1 for line in region if line.is_multi_col and line.has_tabular_value) < 2:
        return None

    # Cluster x-intervals into columns while never merging segments from the same line
    columns: list[list[Any]] = []  # [x0, x1, set_of_line_indices]
    for line_idx, line in enumerate(region):
        for sx0, sx1, _ in line.segments:
            if not line.is_multi_col:
                continue
            matched_col = None
            for col in columns:
                if line_idx in col[2]:
                    continue
                if min(col[1], sx1 + 4.0) - max(col[0], sx0 - 4.0) > 0:
                    matched_col = col
                    break
            if matched_col is not None:
                matched_col[0] = min(matched_col[0], sx0)
                matched_col[1] = max(matched_col[1], sx1)
                matched_col[2].add(line_idx)
            else:
                columns.append([sx0, sx1, {line_idx}])

    # Second pass: merge overlapping columns from disjoint lines (e.g., wide headers above narrow numbers)
    merged = True
    while merged:
        merged = False
        columns.sort(key=lambda c: c[0])
        for i in range(len(columns)):
            for j in range(i + 1, len(columns)):
                a, b = columns[i], columns[j]
                if not (a[2] & b[2]) and min(a[1], b[1]) - max(a[0], b[0]) > -2.0:
                    a[0] = min(a[0], b[0])
                    a[1] = max(a[1], b[1])
                    a[2] |= b[2]
                    columns.pop(j)
                    merged = True
                    break
            if merged:
                break

    columns.sort(key=lambda c: c[0])
    if len(columns) < 2 or len(columns) > 12:
        return None

    rows: list[list[str | None]] = []
    for line in region:
        row: list[str] = [""] * len(columns)
        if not line.is_multi_col:
            row[0] = line.segments[0][2]
            rows.append(row)  # type: ignore[arg-type]
            continue

        for sx0, sx1, seg_text in line.segments:
            best_idx = 0
            best_score = float("-inf")
            seg_mid = (sx0 + sx1) / 2.0
            for idx, (cx0, cx1, _) in enumerate(columns):
                overlap = min(cx1, sx1) - max(cx0, sx0)
                col_mid = (cx0 + cx1) / 2.0
                score = overlap * 10.0 - abs(seg_mid - col_mid) * 0.01
                if score > best_score:
                    best_score = score
                    best_idx = idx
            row[best_idx] = f"{row[best_idx]} {seg_text}".strip() if row[best_idx] else seg_text
        rows.append(row)  # type: ignore[arg-type]

    # Guard against multi-column prose/magazine pages: reject bulleted prose and require compact numeric column
    bullet_lines = sum(
        1 for r in rows if any((cell or "").lstrip().startswith("•") for cell in r)
    )
    if bullet_lines >= 2:
        return None

    col_has_compact_numbers = False
    for col_idx in range(len(columns)):
        vals = [r[col_idx] or "" for r in rows if r[col_idx]]
        tabular_hits = sum(1 for v in vals if _looks_tabular_value(v))
        if (
            tabular_hits >= 2
            and vals
            and (tabular_hits / len(vals)) >= 0.35
            and (sum(len(v) for v in vals) / len(vals)) <= 24
        ):
            col_has_compact_numbers = True
            break
    if not col_has_compact_numbers:
        return None

    md_table = _table_to_markdown(rows)
    if not md_table:
        return None

    bbox = fitz.Rect(
        min(line.x0 for line in region) - 2.0,
        min(line.y0 for line in region) - 2.0,
        max(line.x1 for line in region) + 2.0,
        max(line.y1 for line in region) + 2.0,
    )
    return bbox, md_table


def _extract_borderless_tables_from_words(
    page: fitz.Page,
    existing_table_rects: list[fitz.Rect],
) -> list[tuple[fitz.Rect, str]]:
    """Detect whitespace-aligned / horizontal-rule-only financial tables missed by find_tables()."""
    words = page.get_text("words")
    lines = _group_words_into_lines(words, existing_table_rects)
    if len(lines) < 3:
        return []

    results: list[tuple[fitz.Rect, str]] = []
    i = 0
    while i < len(lines):
        if not lines[i].is_multi_col:
            i += 1
            continue

        region = [lines[i]]
        j = i + 1
        while j < len(lines):
            gap = lines[j].y0 - region[-1].y1
            if gap > 28.0:
                break
            if lines[j].is_multi_col:
                region.append(lines[j])
                j += 1
            elif (
                len(lines[j].segments) == 1
                and len(lines[j].segments[0][2]) <= 80
                and j + 1 < len(lines)
                and lines[j + 1].is_multi_col
                and (lines[j + 1].y0 - lines[j].y1) <= 24.0
            ):
                # Keep single-line subheadings inside Balance Sheets (e.g., "Non-current assets")
                region.append(lines[j])
                j += 1
            else:
                break

        while region and not region[-1].is_multi_col:
            region.pop()

        parsed = _build_table_from_visual_lines(region)
        if parsed is not None:
            results.append(parsed)
            i = j
        else:
            i += 1

    return results


def _rect_overlap_ratio(block_rect: fitz.Rect, table_rect: fitz.Rect) -> float:
    intersection = block_rect & table_rect
    if intersection.is_empty:
        return 0.0
    block_area = max(block_rect.get_area(), 1e-6)
    return intersection.get_area() / block_area


def _infer_section_heading(text: str, current_section: str) -> str:
    first_lines = [line.strip() for line in text.splitlines() if line.strip()][:3]
    for line in first_lines:
        if len(line) < 4 or len(line) > 100:
            continue
        if not line[0].isupper() and not line[0].isdigit():
            continue
        if line.endswith((".", ",", ";", ":")) or ". " in line or len(line.split()) > 14:
            continue
        lower = line.lower()
        if any(keyword in lower for keyword in _SECTION_KEYWORDS):
            return line
        if line.isupper() and sum(ch.isalpha() for ch in line) >= 6:
            return line.title()
    return current_section


def extract_pdf_with_pymupdf(pdf_path: str | Path) -> ExtractedDocument:
    """
    Strictly local extraction using PyMuPDF (fitz) only.
    Preserves financial tables as Markdown and avoids duplicating table text.
    """
    path = Path(pdf_path)
    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")

    blocks: list[ExtractedBlock] = []
    low_text_pages: list[int] = []
    current_section = "General / Front Matter"

    with fitz.open(path) as doc:
        page_count = len(doc)

        for idx, page in enumerate(doc):
            page_number = idx + 1
            page_items: list[tuple[float, float, str, str]] = []
            table_rects: list[fitz.Rect] = []

            # 1. Extract gridded financial tables using PyMuPDF
            try:
                found_tables = page.find_tables()
                for table in found_tables.tables:
                    raw_rows = table.extract()
                    md_table = _table_to_markdown(raw_rows)
                    if not md_table:
                        continue
                    rect = fitz.Rect(table.bbox)
                    table_rects.append(rect)
                    page_items.append((rect.y0, rect.x0, "table", md_table))
            except Exception as exc:
                logger.warning("PyMuPDF find_tables failed on page %d: %s", page_number, exc)

            # 2. Extract horizontal-rule / borderless financial tables via word-coordinate layout
            try:
                for rect, md_table in _extract_borderless_tables_from_words(page, table_rects):
                    table_rects.append(rect)
                    page_items.append((rect.y0, rect.x0, "table", md_table))
            except Exception as exc:
                logger.warning("Borderless table extraction failed on page %d: %s", page_number, exc)

            # 3. Extract layout-aware text blocks outside detected tables
            raw_blocks = page.get_text("blocks")
            raw_text_chars = 0

            for b in raw_blocks:
                x0, y0, x1, y1, text, _block_no, block_type = b
                if block_type != 0:  # 0 = text block
                    continue
                cleaned = re.sub(r"[ \t]+", " ", text).strip()
                if not cleaned:
                    continue

                raw_text_chars += len(cleaned)
                block_rect = fitz.Rect(x0, y0, x1, y1)

                # Skip text blocks already captured inside a table bounding box
                if any(_rect_overlap_ratio(block_rect, t_rect) > 0.55 for t_rect in table_rects):
                    continue

                page_items.append((y0, x0, "text", cleaned))

            if raw_text_chars < 30 and not table_rects:
                low_text_pages.append(page_number)

            # 4. Restore top-to-bottom reading order and track section headers
            page_items.sort(key=lambda item: (round(item[0], 1), item[1]))
            for y0, _x0, item_type, content in page_items:
                if item_type == "text":
                    current_section = _infer_section_heading(content, current_section)
                blocks.append(
                    ExtractedBlock(
                        page_number=page_number,
                        block_type=item_type,
                        content=content,
                        section=current_section,
                        y0=y0,
                    )
                )

    return ExtractedDocument(
        filename=path.name,
        page_count=page_count,
        blocks=blocks,
        low_text_pages=low_text_pages,
    )
