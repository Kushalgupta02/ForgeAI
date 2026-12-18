"""Generic multi-format document parser with graceful error handling."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import docx
import pandas as pd
import PyPDF2

from app.ingestion.sanitizer import detect_prompt_injection
from schemas.documents import (
    DocumentSection,
    DocumentType,
    IngestionError,
    IngestionResult,
    ParsedDocument,
)

SUPPORTED_EXTENSIONS: dict[str, DocumentType] = {
    ".pdf": "pdf",
    ".txt": "txt",
    ".md": "md",
    ".markdown": "md",
    ".csv": "csv",
    ".docx": "docx",
}


def _normalize_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _make_doc_id(path: Path) -> str:
    digest = hashlib.sha1(str(path).encode("utf-8")).hexdigest()[:8]
    stem = re.sub(r"[^a-zA-Z0-9]+", "_", path.stem).strip("_").lower() or "doc"
    return f"{stem}_{digest}"


def _parse_pdf(path: Path) -> tuple[str, list[DocumentSection]]:
    reader = PyPDF2.PdfReader(str(path))
    sections: list[DocumentSection] = []
    full_parts: list[str] = []
    for idx, page in enumerate(reader.pages, start=1):
        extracted = _normalize_text(page.extract_text() or "")
        if extracted:
            sections.append(
                DocumentSection(
                    section_id=f"page_{idx}",
                    title=f"Page {idx}",
                    page_number=idx,
                    text=extracted,
                    char_count=len(extracted),
                )
            )
            full_parts.append(extracted)
    return "\n\n".join(full_parts), sections


def _parse_markdown(path: Path) -> tuple[str, list[DocumentSection]]:
    raw = _normalize_text(path.read_text(encoding="utf-8", errors="replace"))
    if not raw:
        return "", []
    lines = raw.split("\n")
    sections: list[DocumentSection] = []
    current_title = "Overview"
    current_lines: list[str] = []
    sec_idx = 0

    for line in lines:
        heading_match = re.match(r"^(#{1,4})\s+(.+)$", line.strip())
        if heading_match:
            body = _normalize_text("\n".join(current_lines))
            if body:
                sec_idx += 1
                sections.append(
                    DocumentSection(
                        section_id=f"sec_{sec_idx}",
                        title=current_title,
                        text=body,
                        char_count=len(body),
                    )
                )
            current_title = heading_match.group(2).strip()
            current_lines = [line]
        else:
            current_lines.append(line)

    tail = _normalize_text("\n".join(current_lines))
    if tail:
        sec_idx += 1
        sections.append(
            DocumentSection(
                section_id=f"sec_{sec_idx}",
                title=current_title,
                text=tail,
                char_count=len(tail),
            )
        )
    return raw, sections


def _parse_txt(path: Path) -> tuple[str, list[DocumentSection]]:
    raw = _normalize_text(path.read_text(encoding="utf-8", errors="replace"))
    if not raw:
        return "", []
    paragraphs = [p.strip() for p in raw.split("\n\n") if p.strip()]
    sections: list[DocumentSection] = []
    # Group paragraphs into ~1500 char sections for cleaner provenance
    buf: list[str] = []
    buf_len = 0
    idx = 0
    for para in paragraphs:
        buf.append(para)
        buf_len += len(para)
        if buf_len >= 1500:
            idx += 1
            text_block = "\n\n".join(buf)
            sections.append(
                DocumentSection(
                    section_id=f"sec_{idx}",
                    title=f"Section {idx}",
                    text=text_block,
                    char_count=len(text_block),
                )
            )
            buf, buf_len = [], 0
    if buf:
        idx += 1
        text_block = "\n\n".join(buf)
        sections.append(
            DocumentSection(
                section_id=f"sec_{idx}",
                title=f"Section {idx}",
                text=text_block,
                char_count=len(text_block),
            )
        )
    return raw, sections


def _parse_docx(path: Path) -> tuple[str, list[DocumentSection]]:
    document = docx.Document(str(path))
    sections: list[DocumentSection] = []
    current_title = "Document Body"
    current_lines: list[str] = []
    sec_idx = 0

    for para in document.paragraphs:
        txt = para.text.strip()
        if not txt:
            continue
        style_name = (para.style.name or "").lower() if para.style else ""
        if "heading" in style_name:
            body = _normalize_text("\n".join(current_lines))
            if body:
                sec_idx += 1
                sections.append(
                    DocumentSection(
                        section_id=f"sec_{sec_idx}",
                        title=current_title,
                        text=body,
                        char_count=len(body),
                    )
                )
            current_title = txt
            current_lines = [txt]
        else:
            current_lines.append(txt)

    for t_idx, table in enumerate(document.tables, start=1):
        rows_txt = []
        for row in table.rows:
            cells = [c.text.strip().replace("\n", " ") for c in row.cells]
            if any(cells):
                rows_txt.append(" | ".join(cells))
        if rows_txt:
            current_lines.append(f"[Table {t_idx}]\n" + "\n".join(rows_txt))

    tail = _normalize_text("\n".join(current_lines))
    if tail:
        sec_idx += 1
        sections.append(
            DocumentSection(
                section_id=f"sec_{sec_idx}",
                title=current_title,
                text=tail,
                char_count=len(tail),
            )
        )
    full_text = _normalize_text("\n\n".join(s.text for s in sections))
    return full_text, sections


def _parse_csv(path: Path) -> tuple[str, list[DocumentSection], list[str], int]:
    df = pd.read_csv(path)
    columns = [str(c) for c in df.columns]
    row_count = int(len(df))
    if row_count == 0 and not columns:
        return "", [], [], 0

    header_line = "Columns: " + ", ".join(columns)
    lines: list[str] = [f"CSV Table: {path.name} ({row_count} rows)", header_line]
    sections: list[DocumentSection] = []

    batch_size = 15
    for start in range(0, max(row_count, 1), batch_size):
        subset = df.iloc[start : start + batch_size]
        row_strs = []
        for r_idx, (_, row) in enumerate(subset.iterrows(), start=start + 1):
            kv = "; ".join(f"{col}={row[col]}" for col in columns)
            row_strs.append(f"Row {r_idx}: {kv}")
        sec_text = f"{header_line}\n" + "\n".join(row_strs)
        sec_num = (start // batch_size) + 1
        sections.append(
            DocumentSection(
                section_id=f"rows_{start + 1}_{start + len(subset)}",
                title=f"Rows {start + 1}-{start + len(subset)} ({path.name})",
                text=sec_text,
                char_count=len(sec_text),
            )
        )
        lines.extend(row_strs)

    return _normalize_text("\n".join(lines)), sections, columns, row_count


def parse_document_file(path: Path) -> tuple[ParsedDocument | None, IngestionError | None]:
    """Parse a single supported file, returning either ParsedDocument or IngestionError."""
    if not path.is_file():
        return None, IngestionError(
            filename=path.name,
            source_path=str(path),
            reason="Path is not a regular file.",
            error_type="INVALID_PATH",
        )

    ext = path.suffix.lower()
    doc_type = SUPPORTED_EXTENSIONS.get(ext)
    if doc_type is None:
        return None, IngestionError(
            filename=path.name,
            source_path=str(path),
            reason=f"Unsupported file extension '{ext or '(none)'}'. Supported: {', '.join(sorted(SUPPORTED_EXTENSIONS))}",
            error_type="UNSUPPORTED_FORMAT",
        )

    if path.stat().st_size == 0:
        return None, IngestionError(
            filename=path.name,
            source_path=str(path),
            reason="File is empty (0 bytes).",
            error_type="EMPTY_FILE",
        )

    try:
        csv_cols: list[str] = []
        csv_rows = 0
        is_tabular = False
        if doc_type == "pdf":
            raw_text, sections = _parse_pdf(path)
        elif doc_type == "md":
            raw_text, sections = _parse_markdown(path)
        elif doc_type == "txt":
            raw_text, sections = _parse_txt(path)
        elif doc_type == "docx":
            raw_text, sections = _parse_docx(path)
        elif doc_type == "csv":
            raw_text, sections, csv_cols, csv_rows = _parse_csv(path)
            is_tabular = True
        else:
            raw_text, sections = "", []

        if not raw_text.strip():
            return None, IngestionError(
                filename=path.name,
                source_path=str(path),
                reason="Document contained no extractable text.",
                error_type="EMPTY_CONTENT",
            )

        warnings = detect_prompt_injection(raw_text)
        word_count = len(raw_text.split())
        doc = ParsedDocument(
            doc_id=_make_doc_id(path),
            filename=path.name,
            source_path=str(path),
            doc_type=doc_type,
            raw_text=raw_text,
            sections=sections,
            metadata={
                "extension": ext,
                "size_bytes": path.stat().st_size,
                "section_count": len(sections),
            },
            word_count=word_count,
            injection_warnings=warnings,
            is_tabular=is_tabular,
            csv_columns=csv_cols,
            csv_row_count=csv_rows,
        )
        return doc, None
    except Exception as exc:
        return None, IngestionError(
            filename=path.name,
            source_path=str(path),
            reason=f"Failed to parse {doc_type.upper()}: {exc}",
            error_type="CORRUPTED_OR_PARSE_ERROR",
        )


def ingest_directory(doc_dir: str | Path) -> IngestionResult:
    """Recursively ingest all files in a directory, recording non-fatal file errors."""
    root = Path(doc_dir)
    if not root.exists() or not root.is_dir():
        return IngestionResult(
            source_dir=str(root),
            errors=[
                IngestionError(
                    filename=root.name,
                    source_path=str(root),
                    reason="Document directory does not exist or is not a directory.",
                    error_type="MISSING_DIRECTORY",
                )
            ],
        )

    files = sorted(
        p for p in root.rglob("*")
        if p.is_file() and not p.name.startswith(".") and "__MACOSX" not in p.parts
    )
    documents: list[ParsedDocument] = []
    errors: list[IngestionError] = []
    injection_alerts: list[str] = []

    for fpath in files:
        doc, err = parse_document_file(fpath)
        if err is not None:
            errors.append(err)
            continue
        assert doc is not None
        documents.append(doc)
        if doc.injection_warnings:
            injection_alerts.append(
                f"{doc.filename}: detected potential prompt-injection pattern(s): {', '.join(doc.injection_warnings)}"
            )

    return IngestionResult(
        source_dir=str(root),
        documents=documents,
        errors=errors,
        total_files_scanned=len(files),
        total_words=sum(d.word_count for d in documents),
        injection_alerts=injection_alerts,
    )
