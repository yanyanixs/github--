"""Qwen Embedding implementation (Alibaba Cloud DashScope, OpenAI-compatible).

Qwen Text Embedding models (text-embedding-v3, text-embedding-v2, etc.) are
accessible via DashScope's OpenAI-compatible endpoint.
"""

from __future__ import annotations

from typing import Any, List, Optional

from src.libs.embedding.openai_embedding import OpenAIEmbedding


class QwenEmbeddingError(RuntimeError):
    """Raised when Qwen Embedding API call fails."""


class QwenEmbedding(OpenAIEmbedding):
    """Qwen Embedding provider implementation (DashScope OpenAI-compatible API).

    Authentication uses a DashScope API key in the standard Bearer-token
    Authorization header — identical to OpenAI's auth scheme.

    DashScope text-embedding-v3 limits batch size to 10 texts per API call.
    This class automatically splits larger batches into sub-batches of 10.

    Configuration in settings.yaml::

        embedding:
          provider: "qwen"
          model: "text-embedding-v3"
          dimensions: 1024
          api_key: "sk-..."           # DashScope API key

    Example:
        >>> from src.core.settings import load_settings
        >>> settings = load_settings('config/settings.yaml')
        >>> embedding = QwenEmbedding(settings)
        >>> vectors = embedding.embed(['你好世界', 'hello world'])
    """

    DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"

    # DashScope enforces a hard limit of 10 texts per embedding API call.
    _MAX_BATCH_SIZE = 10

    def embed(
        self,
        texts: List[str],
        trace: Optional[Any] = None,
        **kwargs: Any,
    ) -> List[List[float]]:
        """Generate embeddings, auto-splitting into sub-batches of 10.

        DashScope's text-embedding API rejects requests with >10 inputs.
        This override transparently chunks the request so callers don't
        need to worry about the provider-specific limit.
        """
        if len(texts) <= self._MAX_BATCH_SIZE:
            return super().embed(texts, trace=trace, **kwargs)

        all_vectors: List[List[float]] = []
        for start in range(0, len(texts), self._MAX_BATCH_SIZE):
            batch = texts[start : start + self._MAX_BATCH_SIZE]
            batch_vectors = super().embed(batch, trace=trace, **kwargs)
            all_vectors.extend(batch_vectors)
        return all_vectors
