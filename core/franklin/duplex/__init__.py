"""Registry of plug-and-play full-duplex realtime voice providers."""

from __future__ import annotations

from ..config import DuplexCfg
from .base import DuplexEvent, DuplexProvider, SessionContext
from .gemini_live import GeminiLiveProvider
from .openai_live import OpenAILiveProvider


def create_duplex_provider(cfg: DuplexCfg, ws_connect=None) -> DuplexProvider:
    name = cfg.provider.lower().strip()
    if name in ("openai", "openai_live", "gpt_live", "gpt-live"):
        return OpenAILiveProvider(cfg.openai_live, ws_connect=ws_connect)
    if name in ("gemini", "gemini_live", "gemini-live"):
        return GeminiLiveProvider(cfg.gemini_live, ws_connect=ws_connect)
    raise ValueError(f"Unknown duplex provider '{cfg.provider}'. Supported: openai_live, gemini_live, turns")


__all__ = [
    "DuplexEvent",
    "DuplexProvider",
    "SessionContext",
    "OpenAILiveProvider",
    "GeminiLiveProvider",
    "create_duplex_provider",
]
