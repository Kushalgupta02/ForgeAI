"""Provider-agnostic text embedding backends with deterministic local fallback."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import httpx
import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


class BaseEmbedder(ABC):
    """Abstract dense embedder for document chunks and queries."""

    provider_name: str = "base"

    @abstractmethod
    def fit_transform(self, texts: list[str]) -> np.ndarray:
        """Fit on corpus texts (if needed) and return L2-normalized vectors."""

    @abstractmethod
    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query string into the same normalized vector space."""


class TfidfSvdEmbedder(BaseEmbedder):
    """Zero-dependency local semantic-lexical embedder using TF-IDF + SVD."""

    provider_name = "tfidf_svd"

    def __init__(self, max_components: int = 128) -> None:
        self.max_components = max_components
        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            sublinear_tf=True,
            max_features=8000,
        )
        self.svd: Optional[TruncatedSVD] = None

    def fit_transform(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        tfidf = self.vectorizer.fit_transform(texts)
        n_samples, n_features = tfidf.shape
        if n_samples >= 4 and n_features >= 4:
            k = min(self.max_components, n_samples - 1, n_features - 1)
            if k >= 2:
                self.svd = TruncatedSVD(n_components=k, random_state=42)
                dense = self.svd.fit_transform(tfidf)
                return normalize(dense, norm="l2").astype(np.float32)
        self.svd = None
        return normalize(tfidf.toarray(), norm="l2").astype(np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        vec = self.vectorizer.transform([query])
        if self.svd is not None:
            dense = self.svd.transform(vec)
            return normalize(dense, norm="l2").astype(np.float32)[0]
        return normalize(vec.toarray(), norm="l2").astype(np.float32)[0]


class OllamaEmbedder(BaseEmbedder):
    """Ollama embeddings endpoint with automatic fallback to TfidfSvdEmbedder."""

    provider_name = "ollama"

    def __init__(self, base_url: str, model: str, timeout_seconds: int = 30) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout_seconds
        self._fallback = TfidfSvdEmbedder()
        self._use_fallback = False

    def _fetch_embedding(self, text: str) -> np.ndarray:
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(
                f"{self.base_url}/api/embeddings",
                json={"model": self.model, "prompt": text},
            )
            if resp.status_code == 404:
                resp = client.post(
                    f"{self.base_url}/api/embed",
                    json={"model": self.model, "input": text},
                )
            resp.raise_for_status()
            data = resp.json()
        vec = data.get("embedding")
        if vec is None and isinstance(data.get("embeddings"), list) and data["embeddings"]:
            vec = data["embeddings"][0]
        if not vec:
            raise ValueError("Ollama returned empty embedding vector.")
        arr = np.asarray(vec, dtype=np.float32)
        norm = np.linalg.norm(arr)
        return arr / norm if norm > 0 else arr

    def fit_transform(self, texts: list[str]) -> np.ndarray:
        try:
            vectors = [self._fetch_embedding(t) for t in texts]
            return np.vstack(vectors) if vectors else np.zeros((0, 1), dtype=np.float32)
        except Exception:
            self._use_fallback = True
            return self._fallback.fit_transform(texts)

    def embed_query(self, query: str) -> np.ndarray:
        if self._use_fallback:
            return self._fallback.embed_query(query)
        try:
            return self._fetch_embedding(query)
        except Exception:
            self._use_fallback = True
            return self._fallback.embed_query(query)


class OpenAICompatibleEmbedder(BaseEmbedder):
    """OpenAI-compatible /embeddings endpoint with graceful fallback."""

    provider_name = "openai_compatible"

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: Optional[str] = None,
        timeout_seconds: int = 30,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout_seconds
        self._fallback = TfidfSvdEmbedder()
        self._use_fallback = False

    def _fetch_batch(self, texts: list[str]) -> np.ndarray:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        with httpx.Client(timeout=self.timeout) as client:
            resp = client.post(
                f"{self.base_url}/embeddings",
                headers=headers,
                json={"model": self.model, "input": texts},
            )
            resp.raise_for_status()
            data = resp.json()
        items = sorted(data.get("data", []), key=lambda x: x.get("index", 0))
        vecs = np.asarray([it["embedding"] for it in items], dtype=np.float32)
        return normalize(vecs, norm="l2").astype(np.float32)

    def fit_transform(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        try:
            return self._fetch_batch(texts)
        except Exception:
            self._use_fallback = True
            return self._fallback.fit_transform(texts)

    def embed_query(self, query: str) -> np.ndarray:
        if self._use_fallback:
            return self._fallback.embed_query(query)
        try:
            return self._fetch_batch([query])[0]
        except Exception:
            self._use_fallback = True
            return self._fallback.embed_query(query)


def create_embedder(
    provider: str,
    model: str = "nomic-embed-text",
    base_url: str = "http://localhost:11434",
    api_key: Optional[str] = None,
) -> BaseEmbedder:
    if provider == "ollama":
        return OllamaEmbedder(base_url=base_url, model=model)
    if provider == "openai_compatible":
        return OpenAICompatibleEmbedder(base_url=base_url, model=model, api_key=api_key)
    return TfidfSvdEmbedder()
