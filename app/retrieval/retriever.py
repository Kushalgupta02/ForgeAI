"""Hybrid BM25+ and vector retriever with reranking and retrieval diagnostics."""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Optional

import numpy as np
from pydantic import BaseModel, Field

from app.ingestion.sanitizer import wrap_untrusted_chunk
from app.retrieval.chunker import chunk_documents
from app.retrieval.embeddings import BaseEmbedder, create_embedder
from schemas.agent_definition import RetrievalConfig
from schemas.documents import DocumentChunk, ParsedDocument

_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+(?:[\-_][a-zA-Z0-9]+)*")


def _tokenize(text: str) -> list[str]:
    tokens = []
    for raw in _TOKEN_RE.findall(text.lower()):
        tokens.append(raw)
        if "-" in raw or "_" in raw:
            parts = re.split(r"[\-_]", raw)
            tokens.extend(p for p in parts if len(p) >= 2)
    return tokens


class RetrievedChunkScore(BaseModel):
    """Diagnostics for a single retrieved chunk."""

    chunk: DocumentChunk
    bm25_score: float
    dense_score: float
    hybrid_score: float
    rerank_score: float
    rank: int


class RetrievalDiagnostics(BaseModel):
    """Full diagnostics returned per retrieval query."""

    query: str
    total_indexed_chunks: int
    returned_count: int
    hits: list[RetrievedChunkScore] = Field(default_factory=list)
    assembled_context: str = ""
    source_filenames: list[str] = Field(default_factory=list)
    chunk_ids: list[str] = Field(default_factory=list)


class BM25Index:
    """Lightweight pure-Python BM25+ index for exact keyword and SKU retrieval."""

    def __init__(self, k1: float = 1.5, b: float = 0.75, delta: float = 0.5) -> None:
        self.k1 = k1
        self.b = b
        self.delta = delta
        self.doc_freqs: list[Counter[str]] = []
        self.doc_lens: list[int] = []
        self.avgdl: float = 0.0
        self.idf: dict[str, float] = {}
        self.n_docs: int = 0

    def fit(self, corpus_texts: list[str]) -> None:
        self.n_docs = len(corpus_texts)
        self.doc_freqs = []
        self.doc_lens = []
        df: Counter[str] = Counter()

        for text in corpus_texts:
            tokens = _tokenize(text)
            tf = Counter(tokens)
            self.doc_freqs.append(tf)
            self.doc_lens.append(len(tokens))
            for tok in tf:
                df[tok] += 1

        self.avgdl = sum(self.doc_lens) / max(1, self.n_docs)
        self.idf = {
            tok: math.log((self.n_docs + 1.0) / (freq + 0.5)) + 1.0
            for tok, freq in df.items()
        }

    def score_all(self, query: str) -> np.ndarray:
        if self.n_docs == 0:
            return np.zeros(0, dtype=np.float32)
        q_tokens = _tokenize(query)
        scores = np.zeros(self.n_docs, dtype=np.float32)
        if not q_tokens:
            return scores

        for idx in range(self.n_docs):
            tf_map = self.doc_freqs[idx]
            dl = self.doc_lens[idx]
            norm_len = 1.0 - self.b + self.b * (dl / max(1e-6, self.avgdl))
            total = 0.0
            for tok in q_tokens:
                if tok not in tf_map:
                    continue
                tf = tf_map[tok]
                idf = self.idf.get(tok, 0.0)
                num = tf * (self.k1 + 1.0)
                den = tf + self.k1 * norm_len
                total += idf * ((num / max(1e-6, den)) + self.delta)
            scores[idx] = total
        return scores


class HybridRetriever:
    """Configurable hybrid retriever combining BM25+, dense embeddings, RRF, and reranking."""

    def __init__(
        self,
        chunks: list[DocumentChunk],
        config: RetrievalConfig,
        embedder: Optional[BaseEmbedder] = None,
        base_url: str = "http://localhost:11434",
        api_key: Optional[str] = None,
    ) -> None:
        self.chunks = chunks
        self.config = config
        self.embedder = embedder or create_embedder(
            provider=config.embedding_provider,
            model=config.embedding_model,
            base_url=base_url,
            api_key=api_key,
        )
        self.bm25 = BM25Index()
        self.dense_matrix: np.ndarray = np.zeros((0, 1), dtype=np.float32)
        self._build_index()

    @classmethod
    def from_documents(
        cls,
        documents: list[ParsedDocument],
        config: RetrievalConfig,
        base_url: str = "http://localhost:11434",
        api_key: Optional[str] = None,
    ) -> "HybridRetriever":
        chunks = chunk_documents(
            documents=documents,
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
        )
        return cls(chunks=chunks, config=config, base_url=base_url, api_key=api_key)

    def _build_index(self) -> None:
        if not self.chunks:
            return
        texts = [
            f"{c.filename} {c.section_title}\n{c.text}"
            for c in self.chunks
        ]
        self.bm25.fit(texts)
        self.dense_matrix = self.embedder.fit_transform(texts)

    def _rerank_bonus(self, query: str, chunk: DocumentChunk) -> float:
        q_tokens = set(_tokenize(query))
        if not q_tokens:
            return 0.0
        chunk_tokens = set(_tokenize(f"{chunk.section_title} {chunk.text}"))
        coverage = len(q_tokens & chunk_tokens) / len(q_tokens)
        heading_tokens = set(_tokenize(chunk.section_title))
        heading_overlap = len(q_tokens & heading_tokens) / len(q_tokens)
        exact_code_bonus = 0.0
        for code in re.findall(r"\b[A-Za-z]{2,}[\-_][A-Za-z0-9\-_]{1,}\b", query):
            if code.lower() in chunk.text.lower():
                exact_code_bonus = 0.25
                break
        return 0.20 * coverage + 0.15 * heading_overlap + exact_code_bonus

    def retrieve(self, query: str, top_k: Optional[int] = None) -> RetrievalDiagnostics:
        k = top_k or self.config.top_k
        if not self.chunks or not query.strip():
            return RetrievalDiagnostics(
                query=query,
                total_indexed_chunks=len(self.chunks),
                returned_count=0,
            )

        bm25_raw = self.bm25.score_all(query)
        bm25_max = float(np.max(bm25_raw)) if len(bm25_raw) else 0.0
        bm25_norm = bm25_raw / bm25_max if bm25_max > 0 else np.zeros_like(bm25_raw)

        q_vec = self.embedder.embed_query(query)
        if self.dense_matrix.shape[0] == len(self.chunks) and q_vec.shape[0] == self.dense_matrix.shape[1]:
            dense_raw = np.dot(self.dense_matrix, q_vec)
            dense_norm = np.clip(dense_raw, 0.0, 1.0)
        else:
            dense_norm = np.zeros(len(self.chunks), dtype=np.float32)

        # RRF ranks across sparse and dense orderings
        bm25_order = np.argsort(-bm25_norm)
        dense_order = np.argsort(-dense_norm)
        rrf_scores = np.zeros(len(self.chunks), dtype=np.float32)
        for rank_idx, doc_idx in enumerate(bm25_order):
            rrf_scores[doc_idx] += (1.0 - self.config.hybrid_alpha) * (1.0 / (60.0 + rank_idx + 1))
        for rank_idx, doc_idx in enumerate(dense_order):
            rrf_scores[doc_idx] += self.config.hybrid_alpha * (1.0 / (60.0 + rank_idx + 1))
        rrf_max = float(np.max(rrf_scores)) if len(rrf_scores) else 0.0
        rrf_norm = rrf_scores / rrf_max if rrf_max > 0 else rrf_scores

        alpha = self.config.hybrid_alpha
        hybrid_scores = (
            0.70 * (alpha * dense_norm + (1.0 - alpha) * bm25_norm)
            + 0.30 * rrf_norm
        )

        # Gather candidate pool before rerank
        pool_size = min(len(self.chunks), max(k * 3, 12))
        candidate_indices = np.argsort(-hybrid_scores)[:pool_size]

        scored_hits: list[RetrievedChunkScore] = []
        for idx in candidate_indices:
            base_score = float(hybrid_scores[idx])
            if base_score < self.config.min_score_threshold and float(bm25_norm[idx]) < 0.15:
                continue
            chunk = self.chunks[int(idx)]
            rerank_val = base_score + (self._rerank_bonus(query, chunk) if self.config.rerank else 0.0)
            scored_hits.append(
                RetrievedChunkScore(
                    chunk=chunk,
                    bm25_score=round(float(bm25_norm[idx]), 4),
                    dense_score=round(float(dense_norm[idx]), 4),
                    hybrid_score=round(base_score, 4),
                    rerank_score=round(rerank_val, 4),
                    rank=0,
                )
            )

        scored_hits.sort(key=lambda h: h.rerank_score, reverse=True)
        selected = scored_hits[:k]

        context_blocks: list[str] = []
        used_chars = 0
        final_hits: list[RetrievedChunkScore] = []
        for rank_pos, hit in enumerate(selected, start=1):
            wrapped = wrap_untrusted_chunk(
                chunk_text=hit.chunk.text,
                filename=hit.chunk.filename,
                section_title=hit.chunk.section_title,
                chunk_id=hit.chunk.chunk_id,
                page_number=hit.chunk.page_number,
                flagged_injection=hit.chunk.contains_injection_signal,
            )
            if used_chars + len(wrapped) > self.config.max_context_chars and final_hits:
                break
            hit.rank = rank_pos
            final_hits.append(hit)
            context_blocks.append(wrapped)
            used_chars += len(wrapped) + 2

        seen_files: list[str] = []
        for h in final_hits:
            if h.chunk.filename not in seen_files:
                seen_files.append(h.chunk.filename)

        return RetrievalDiagnostics(
            query=query,
            total_indexed_chunks=len(self.chunks),
            returned_count=len(final_hits),
            hits=final_hits,
            assembled_context="\n\n".join(context_blocks),
            source_filenames=seen_files,
            chunk_ids=[h.chunk.chunk_id for h in final_hits],
        )
