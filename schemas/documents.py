"""Document ingestion and capability map schemas."""

from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field


DocumentType = Literal["pdf", "txt", "md", "csv", "docx", "unknown"]


class DocumentSection(BaseModel):
    """Logical section or page extracted from a source document."""

    section_id: str
    title: str
    page_number: Optional[int] = None
    text: str
    char_count: int = 0


class ParsedDocument(BaseModel):
    """Normalized representation of a single ingested source file."""

    doc_id: str
    filename: str
    source_path: str
    doc_type: DocumentType
    raw_text: str
    sections: list[DocumentSection] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    word_count: int = 0
    injection_warnings: list[str] = Field(default_factory=list)
    is_tabular: bool = False
    csv_columns: list[str] = Field(default_factory=list)
    csv_row_count: int = 0


class DocumentChunk(BaseModel):
    """Chunked unit of document evidence with provenance metadata."""

    chunk_id: str
    doc_id: str
    filename: str
    doc_type: DocumentType
    section_title: str = "General"
    page_number: Optional[int] = None
    chunk_index: int = 0
    text: str
    token_estimate: int = 0
    contains_injection_signal: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class IngestionError(BaseModel):
    """Non-fatal error recorded when a file cannot be ingested cleanly."""

    filename: str
    source_path: str
    reason: str
    error_type: str


class IngestionResult(BaseModel):
    """Result of scanning and parsing a document folder."""

    source_dir: str
    documents: list[ParsedDocument] = Field(default_factory=list)
    errors: list[IngestionError] = Field(default_factory=list)
    total_files_scanned: int = 0
    total_words: int = 0
    injection_alerts: list[str] = Field(default_factory=list)


class DocumentCapability(BaseModel):
    """Capability summary for a single document."""

    doc_id: str
    filename: str
    doc_type: DocumentType
    word_count: int
    major_topics: list[str] = Field(default_factory=list)
    entities: list[str] = Field(default_factory=list)
    useful_sections: list[str] = Field(default_factory=list)
    available_knowledge: str = ""
    potential_gaps: list[str] = Field(default_factory=list)
    is_tabular: bool = False
    csv_columns: list[str] = Field(default_factory=list)


class DocumentCapabilityMap(BaseModel):
    """Aggregate Document Capability Map built before requirements & generation."""

    corpus_summary: str
    total_documents: int
    total_words: int
    detected_types: dict[str, int] = Field(default_factory=dict)
    documents: list[DocumentCapability] = Field(default_factory=list)
    corpus_topics: list[str] = Field(default_factory=list)
    corpus_entities: list[str] = Field(default_factory=list)
    tabular_files: list[str] = Field(default_factory=list)
    known_gaps: list[str] = Field(default_factory=list)
