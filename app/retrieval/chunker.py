"""Configurable section-aware document chunking."""

from __future__ import annotations

import re

from app.ingestion.sanitizer import detect_prompt_injection
from schemas.documents import DocumentChunk, DocumentSection, ParsedDocument


def _split_text_with_overlap(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split text along paragraph/sentence boundaries respecting chunk_size and overlap."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    overlap = min(chunk_overlap, max(0, chunk_size // 2))
    chunks: list[str] = []
    start = 0
    text_len = len(cleaned)

    while start < text_len:
        end = min(text_len, start + chunk_size)
        if end < text_len:
            # Prefer breaking at paragraph, newline, or sentence end near the window edge
            window = cleaned[start:end]
            split_pos = max(
                window.rfind("\n\n"),
                window.rfind("\n"),
                window.rfind(". "),
                window.rfind("; "),
            )
            if split_pos > int(chunk_size * 0.45):
                end = start + split_pos + 1
        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= text_len:
            break
        next_start = max(start + 1, end - overlap)
        start = next_start
    return chunks


def _chunk_tabular_section(
    doc: ParsedDocument,
    section: DocumentSection,
    chunk_size: int,
    start_idx: int,
) -> list[DocumentChunk]:
    lines = section.text.split("\n")
    header = lines[0] if lines and lines[0].startswith("Columns:") else ""
    body_lines = lines[1:] if header else lines

    chunks: list[DocumentChunk] = []
    current: list[str] = [header] if header else []
    cur_len = len(header)
    idx = start_idx

    for line in body_lines:
        if current and cur_len + len(line) + 1 > chunk_size and len(current) > (1 if header else 0):
            text_block = "\n".join(current).strip()
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{doc.doc_id}::c{idx}",
                    doc_id=doc.doc_id,
                    filename=doc.filename,
                    doc_type=doc.doc_type,
                    section_title=section.title,
                    page_number=section.page_number,
                    chunk_index=idx,
                    text=text_block,
                    token_estimate=max(1, len(text_block) // 4),
                    contains_injection_signal=bool(detect_prompt_injection(text_block)),
                    metadata={"is_tabular": True, "columns": doc.csv_columns},
                )
            )
            idx += 1
            current = [header] if header else []
            cur_len = len(header)
        current.append(line)
        cur_len += len(line) + 1

    if len(current) > (1 if header else 0) or (not header and current):
        text_block = "\n".join(current).strip()
        if text_block:
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{doc.doc_id}::c{idx}",
                    doc_id=doc.doc_id,
                    filename=doc.filename,
                    doc_type=doc.doc_type,
                    section_title=section.title,
                    page_number=section.page_number,
                    chunk_index=idx,
                    text=text_block,
                    token_estimate=max(1, len(text_block) // 4),
                    contains_injection_signal=bool(detect_prompt_injection(text_block)),
                    metadata={"is_tabular": True, "columns": doc.csv_columns},
                )
            )
    return chunks


def chunk_documents(
    documents: list[ParsedDocument],
    chunk_size: int = 650,
    chunk_overlap: int = 120,
) -> list[DocumentChunk]:
    """Chunk parsed documents into provenance-preserving DocumentChunk objects."""
    all_chunks: list[DocumentChunk] = []
    for doc in documents:
        chunk_idx = 0
        sections = doc.sections or [
            DocumentSection(
                section_id="full",
                title="Document Body",
                text=doc.raw_text,
                char_count=len(doc.raw_text),
            )
        ]
        for sec in sections:
            if doc.is_tabular:
                tab_chunks = _chunk_tabular_section(doc, sec, chunk_size, chunk_idx)
                all_chunks.extend(tab_chunks)
                chunk_idx += len(tab_chunks)
                continue

            pieces = _split_text_with_overlap(sec.text, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
            for piece in pieces:
                all_chunks.append(
                    DocumentChunk(
                        chunk_id=f"{doc.doc_id}::c{chunk_idx}",
                        doc_id=doc.doc_id,
                        filename=doc.filename,
                        doc_type=doc.doc_type,
                        section_title=re.sub(r"^#+\s*", "", sec.title).strip() or "General",
                        page_number=sec.page_number,
                        chunk_index=chunk_idx,
                        text=piece,
                        token_estimate=max(1, len(piece) // 4),
                        contains_injection_signal=bool(detect_prompt_injection(piece)),
                        metadata={"section_id": sec.section_id},
                    )
                )
                chunk_idx += 1
    return all_chunks
