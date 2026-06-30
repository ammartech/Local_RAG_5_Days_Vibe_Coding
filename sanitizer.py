"""
sanitizer.py — Input validation and prompt-injection defense.

Each function does exactly one thing.
"""

import re
import config


def validate_length(text: str) -> str:
    """Truncate input to the configured max length."""
    return text[: config.SECURITY.max_query_length]


def strip_injection_patterns(text: str) -> str:
    """Remove known prompt-injection phrases (case-insensitive)."""
    cleaned = text
    for pattern in config.SECURITY.blocked_patterns:
        cleaned = re.sub(re.escape(pattern), "[BLOCKED]", cleaned, flags=re.IGNORECASE)
    return cleaned


def strip_special_tokens(text: str) -> str:
    """Remove model-specific special tokens that could hijack generation."""
    markers = [
        "<|im_start|>", "<|im_end|>",
        "<|system|>", "<|user|>", "<|assistant|>",
        "<<SYS>>", "<</SYS>>",
        "[INST]", "[/INST]",
    ]
    cleaned = text
    for marker in markers:
        cleaned = cleaned.replace(marker, "")
    return cleaned


def normalize_whitespace(text: str) -> str:
    """Collapse excessive whitespace and newlines."""
    return re.sub(r"\s{3,}", "  ", text).strip()


def sanitize(text: str) -> str:
    """Run the full sanitization pipeline on user input."""
    text = validate_length(text)
    text = strip_injection_patterns(text)
    text = strip_special_tokens(text)
    text = normalize_whitespace(text)
    return text
