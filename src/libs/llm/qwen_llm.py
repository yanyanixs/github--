"""Qwen LLM implementation (Alibaba Cloud DashScope, OpenAI-compatible).

Qwen (通义千问) is accessible via DashScope's OpenAI-compatible API.
This implementation simply overrides the DEFAULT_BASE_URL of OpenAILLM
to point to DashScope's endpoint — no other changes needed.
"""

from __future__ import annotations

from src.libs.llm.openai_llm import OpenAILLM


class QwenLLMError(RuntimeError):
    """Raised when Qwen API call fails."""


class QwenLLM(OpenAILLM):
    """Qwen LLM provider implementation (DashScope OpenAI-compatible API).

    Qwen models (qwen-turbo, qwen-plus, qwen-max, etc.) are accessible via the
    DashScope API which is fully OpenAI-compatible. Authentication uses a
    DashScope API key in the standard Bearer-token Authorization header.

    Configuration in settings.yaml::

        llm:
          provider: "qwen"
          model: "qwen-plus"        # or qwen-turbo, qwen-max
          api_key: "sk-..."         # DashScope API key
          temperature: 0.0
          max_tokens: 4096

    Example:
        >>> from src.core.settings import load_settings
        >>> settings = load_settings('config/settings.yaml')
        >>> llm = QwenLLM(settings)
        >>> response = llm.chat([Message(role='user', content='你好')])
    """

    DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
