"""Qwen Vision LLM implementation (Alibaba Cloud DashScope, OpenAI-compatible).

Qwen-VL models (qwen-vl-max, qwen-vl-plus, qwen2.5-vl-* etc.) support
multimodal inputs (text + image) via DashScope's OpenAI-compatible endpoint.
"""

from __future__ import annotations

from src.libs.llm.openai_vision_llm import OpenAIVisionLLM


class QwenVisionLLMError(RuntimeError):
    """Raised when Qwen Vision API call fails."""


class QwenVisionLLM(OpenAIVisionLLM):
    """Qwen Vision LLM provider (DashScope OpenAI-compatible multimodal API).

    Supports qwen-vl-max, qwen-vl-plus, qwen2.5-vl-72b-instruct, and other
    Qwen-VL variants for image captioning and visual question answering.

    Configuration in settings.yaml::

        vision_llm:
          enabled: true
          provider: "qwen"
          model: "qwen-vl-max"      # or qwen-vl-plus, qwen2.5-vl-7b-instruct
          api_key: "sk-..."          # DashScope API key
          max_image_size: 2048

    Example:
        >>> from src.core.settings import load_settings
        >>> settings = load_settings('config/settings.yaml')
        >>> vision = QwenVisionLLM(settings)
        >>> image = ImageInput(path='diagram.png')
        >>> response = vision.chat_with_image('描述这张图片', image)
    """

    DEFAULT_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
