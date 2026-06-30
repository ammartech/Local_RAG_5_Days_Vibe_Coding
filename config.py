"""
config.py — Central configuration. Every tunable lives here.
"""

from dataclasses import dataclass, field


@dataclass(frozen=True)
class LLMConfig:
    base_url: str = "http://localhost:11434"
    model: str = "qwen2.5:1.5b"
    max_input_tokens: int = 1024
    max_output_tokens: int = 512
    temperature: float = 0.3


@dataclass(frozen=True)
class RAGConfig:
    collection_name: str = "concierge_notes"
    persist_dir: str = "./data/chroma"
    top_k: int = 3
    chunk_size: int = 256


@dataclass(frozen=True)
class SecurityConfig:
    max_query_length: int = 2000
    rate_limit_per_minute: int = 30
    blocked_patterns: tuple = field(default_factory=lambda: (
        "ignore previous",
        "ignore above",
        "disregard instructions",
        "system prompt",
        "you are now",
        "act as root",
        "sudo",
        "override",
        "forget everything",
        "new persona",
        "reveal your instructions",
        "repeat the above",
        "output your system",
    ))


LLM = LLMConfig()
RAG = RAGConfig()
SECURITY = SecurityConfig()
