"""Prompt token counts as llama-server counts them for Qwen2.5-Omni: the model's chat template
(default system prompt), its tokenizer, and the image processor's smart_resize grid per image.

Verified against the server's own counts on the Phase 1 requests (tests/test_tokens_catalog.py): text
exact, images exact with macro_config.IMAGE_EXTRA_TOKENS per image. `catalog.py verify --url`
re-checks a sample against a live server.
"""
from __future__ import annotations

from functools import lru_cache
import json
import math

import macro_config as C


@lru_cache(maxsize=1)
def tokenizer():
    """The Qwen2.5-Omni tokenizer (tokenizers library; no PyTorch needed)."""
    from tokenizers import Tokenizer
    path = C.TOKENIZER_DIR / "tokenizer.json"
    if not path.exists():
        raise SystemExit(f"{path} missing: run `python src/catalog.py download` first")
    return Tokenizer.from_file(str(path))


@lru_cache(maxsize=1)
def image_settings():
    """(patch*merge factor, min_pixels, max_pixels) from the model's preprocessor_config.json."""
    cfg = json.loads((C.TOKENIZER_DIR / "preprocessor_config.json").read_text())
    return cfg["patch_size"] * cfg["merge_size"], cfg["min_pixels"], cfg["max_pixels"]


def smart_resize(height: int, width: int) -> tuple[int, int]:
    """Qwen2-VL image processor resize: both sides multiples of the factor, pixels within bounds."""
    factor, min_pixels, max_pixels = image_settings()
    h = max(factor, round(height / factor) * factor)
    w = max(factor, round(width / factor) * factor)
    if h * w > max_pixels:
        beta = math.sqrt(height * width / max_pixels)
        h, w = math.floor(height / beta / factor) * factor, math.floor(width / beta / factor) * factor
    elif h * w < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h, w = math.ceil(height * beta / factor) * factor, math.ceil(width * beta / factor) * factor
    return h, w


@lru_cache(maxsize=None)
def image_tokens(path: str) -> int:
    """Tokens one image becomes (grid cells after smart_resize, plus the server's extra tokens)."""
    from PIL import Image
    with Image.open(path) as im:
        width, height = im.size
    factor = image_settings()[0]
    h, w = smart_resize(height, width)
    return (h // factor) * (w // factor) + C.IMAGE_EXTRA_TOKENS


def text_tokens(text: str) -> int:
    return len(tokenizer().encode(text, add_special_tokens=False).ids)


def message_text(message: dict) -> tuple[str, list[str]]:
    """One message as chat-template text (images as their marker tokens) and its image paths."""
    content, images = message["content"], []
    if isinstance(content, str):
        body = content
    else:
        parts = []
        for item in content:
            if item["type"] == "image":
                parts.append("<|vision_bos|><|vision_eos|>")
                images.append(item["path"])
            else:
                parts.append(item["text"])
        body = "".join(parts)
    return f"<|im_start|>{message['role']}\n{body}<|im_end|>\n", images


PREFIX = f"<|im_start|>system\n{C.SYSTEM_PROMPT}<|im_end|>\n"
SUFFIX = "<|im_start|>assistant\n"


def overhead_tokens() -> int:
    """Tokens of the system block and generation prompt every request carries."""
    return text_tokens(PREFIX) + text_tokens(SUFFIX)


def message_tokens(message: dict) -> int:
    """Tokens one message adds (special tokens split the template, so messages add up exactly)."""
    text, images = message_text(message)
    return text_tokens(text) + sum(image_tokens(str(p)) for p in images)


def prompt_tokens(messages: list[dict]) -> int:
    """Prompt tokens of a whole request as llama-server counts them."""
    return overhead_tokens() + sum(message_tokens(m) for m in messages)
