from __future__ import annotations

from dataclasses import dataclass

from project2_annual_report_qa.extractor import ExtractedBlock, ExtractedDocument


@dataclass(frozen=True)
class DocumentChunk:
    chunk_id: str
    page_number: int
    section: str
    chunk_type: str  # "text" | "table"
    content: str


def build_table_preserving_chunks(
    document: ExtractedDocument,
    max_text_chars: int = 1800,
    overlap_chars: int = 200,
) -> list[DocumentChunk]:
    """
    Chunk extracted blocks while keeping every financial table intact.
    Attaches page numbers and section metadata to every chunk.
    """
    chunks: list[DocumentChunk] = []
    buffer_texts: list[str] = []
    buffer_len = 0
    buffer_page: int | None = None
    buffer_section: str = ""
    short_captions: list[str] = []
    last_caption_page: int | None = None
    chunk_counter = 1

    def flush_text_buffer() -> None:
        nonlocal buffer_texts, buffer_len, buffer_page, buffer_section, chunk_counter
        if not buffer_texts or buffer_page is None:
            buffer_texts = []
            buffer_len = 0
            return

        joined = "\n\n".join(buffer_texts).strip()
        if joined:
            chunks.append(
                DocumentChunk(
                    chunk_id=f"chunk_{chunk_counter:04d}",
                    page_number=buffer_page,
                    section=buffer_section,
                    chunk_type="text",
                    content=joined,
                )
            )
            chunk_counter += 1

        buffer_texts = []
        buffer_len = 0

    def split_oversized_text(block: ExtractedBlock) -> None:
        nonlocal chunk_counter
        text = block.content
        start = 0
        length = len(text)
        while start < length:
            end = min(start + max_text_chars, length)
            if end < length:
                split_at = text.rfind("\n", start, end)
                if split_at <= start + max_text_chars // 2:
                    split_at = text.rfind(" ", start, end)
                if split_at > start:
                    end = split_at
            piece = text[start:end].strip()
            if piece:
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"chunk_{chunk_counter:04d}",
                        page_number=block.page_number,
                        section=block.section,
                        chunk_type="text",
                        content=piece,
                    )
                )
                chunk_counter += 1
            if end >= length:
                break
            start = max(end - overlap_chars, start + 1)

    for block in document.blocks:
        if last_caption_page is not None and block.page_number != last_caption_page:
            short_captions.clear()
            last_caption_page = None

        if block.block_type == "table":
            flush_text_buffer()
            table_content = block.content
            if short_captions:
                caption_prefix = "\n\n".join(short_captions)
                table_content = f"{caption_prefix}\n\n{table_content}"
                short_captions.clear()
                last_caption_page = None

            # Never split a financial table across chunk boundaries
            chunks.append(
                DocumentChunk(
                    chunk_id=f"chunk_{chunk_counter:04d}",
                    page_number=block.page_number,
                    section=block.section,
                    chunk_type="table",
                    content=table_content,
                )
            )
            chunk_counter += 1
            continue

        # Track up to 2 short headings/units (e.g., statement title + "(₹ in Crores)") right before tables
        if len(block.content) <= 220:
            short_captions = (short_captions + [block.content])[-2:]
            last_caption_page = block.page_number
        else:
            short_captions.clear()
            last_caption_page = None

        # Flush if page or section changes
        if buffer_texts and (
            block.page_number != buffer_page or block.section != buffer_section
        ):
            flush_text_buffer()

        if len(block.content) > max_text_chars:
            flush_text_buffer()
            split_oversized_text(block)
            continue

        if buffer_len + len(block.content) + 2 > max_text_chars and buffer_texts:
            prev_tail = buffer_texts[-1][-overlap_chars:].strip()
            flush_text_buffer()
            if prev_tail:
                buffer_texts.append(prev_tail)
                buffer_len = len(prev_tail)

        buffer_page = block.page_number
        buffer_section = block.section
        buffer_texts.append(block.content)
        buffer_len += len(block.content) + 2

    flush_text_buffer()
    return chunks
