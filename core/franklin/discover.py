"""Automatic local AI agent discovery on the host PC/Mac.

When T2 is plugged into a laptop via USB-C, Franklin Core probes local agents
in priority order so T2 automatically talks to the PC's agent (e.g. Hermes)
with zero manual setup:
  1. Explicit override (~/.config/t2/agent.json or T2_LOCAL_AGENT_URL)
  2. Hermes Agent (~/.hermes/.env + http://127.0.0.1:<port>/v1)
  3. OpenClaw / generic local OpenAI-compatible agents (:8000, :3000)
  4. LM Studio (http://127.0.0.1:1234/v1)
  5. Ollama (http://127.0.0.1:11434/v1)
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from dataclasses import asdict, dataclass
from pathlib import Path

import httpx

from .config import AgentCfg

log = logging.getLogger("franklin.discover")


@dataclass
class DiscoveredAgent:
    id: str
    name: str
    kind: str               # "hermes" | "custom" | "lmstudio" | "ollama" | "configured"
    url: str
    model: str
    api_key: str = ""
    session_key: str = "t2"
    reasoning_effort: str = "low"
    source: str = ""        # human-readable origin (e.g. "~/.hermes/.env")

    def to_agent_cfg(self, timeout_s: float = 600.0) -> AgentCfg:
        # Store raw api_key via a small subclass-like override on AgentCfg
        cfg = _DirectAgentCfg(
            name=self.name,
            url=self.url,
            api_key_env="",
            model=self.model,
            session_key=self.session_key,
            reasoning_effort=self.reasoning_effort,
            timeout_s=timeout_s,
        )
        cfg._direct_key = self.api_key
        return cfg

    def public_dict(self) -> dict:
        d = asdict(self)
        d["has_key"] = bool(d.pop("api_key", ""))
        return d


class _DirectAgentCfg(AgentCfg):
    _direct_key: str = ""

    @property
    def api_key(self) -> str:
        return self._direct_key or super().api_key


def _parse_dotenv_file(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    try:
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip().strip('"').strip("'")
    except OSError:
        pass
    return out


async def _probe_openai_models(
    client: httpx.AsyncClient,
    base_url: str,
    api_key: str = "",
) -> tuple[bool, list[str]]:
    """Return (reachable, model_ids) for an OpenAI-compatible /v1 endpoint."""
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    url = base_url.rstrip("/")
    try:
        r = await client.get(f"{url}/models", headers=headers)
        if r.status_code == 200:
            data = r.json()
            ids = [str(m.get("id", "")) for m in (data.get("data") or []) if isinstance(m, dict) and m.get("id")]
            return True, ids
        # An auth failure does not prove this client can use the endpoint. Treat
        # it as undiscovered rather than selecting an agent with a missing/bad key.
        if r.status_code in (401, 403):
            return False, []
    except Exception:
        pass

    # Fallback health probe (Hermes exposes /health on root)
    root = url[:-3] if url.endswith("/v1") else url
    try:
        r = await client.get(f"{root}/health", headers=headers)
        if r.status_code == 200:
            return True, []
    except Exception:
        pass

    return False, []


async def discover_local_agents(
    fallback_cfg: AgentCfg | None = None,
    home_dir: Path | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> list[DiscoveredAgent]:
    """Probe the local machine for running AI agents, ordered by priority."""
    home = home_dir or Path.home()
    found: list[DiscoveredAgent] = []

    async with httpx.AsyncClient(timeout=httpx.Timeout(1.2, connect=0.6), transport=transport) as client:
        # 1. Explicit local override (~/.config/t2/agent.json or T2_LOCAL_AGENT_URL)
        override_url = os.environ.get("T2_LOCAL_AGENT_URL", "").strip()
        override_key = os.environ.get("T2_LOCAL_AGENT_KEY", "").strip()
        # Unset means "use what the endpoint advertises". An explicitly supplied
        # model remains authoritative even when /models returns a different list.
        override_model = os.environ.get("T2_LOCAL_AGENT_MODEL", "").strip()
        override_name = os.environ.get("T2_LOCAL_AGENT_NAME", "Local Agent").strip()
        cfg_file = home / ".config" / "t2" / "agent.json"
        if not override_url and cfg_file.is_file():
            try:
                j = json.loads(cfg_file.read_text(encoding="utf-8"))
                override_url = str(j.get("url", "")).strip()
                override_key = str(j.get("api_key", "")).strip()
                override_model = str(j.get("model", override_model)).strip()
                override_name = str(j.get("name", override_name)).strip()
            except Exception as e:
                log.warning("Ignoring malformed %s: %s", cfg_file, e)

        if override_url:
            ok, models = await _probe_openai_models(client, override_url, override_key)
            if ok:
                found.append(DiscoveredAgent(
                    id="override",
                    name=override_name,
                    kind="custom",
                    url=override_url,
                    model=override_model or (models[0] if models else "hermes-agent"),
                    api_key=override_key,
                    source=str(cfg_file) if cfg_file.is_file() else "T2_LOCAL_AGENT_URL",
                ))

        # 2. Local Hermes Agent (~/.hermes/.env + port 8642)
        hermes_env = _parse_dotenv_file(home / ".hermes" / ".env")
        hermes_port = hermes_env.get("API_SERVER_PORT", "8642").strip() or "8642"
        hermes_key = hermes_env.get("API_SERVER_KEY") or os.environ.get("HERMES_API_KEY", "").strip()
        hermes_url = f"http://127.0.0.1:{hermes_port}/v1"

        # Probe Hermes, generic local agents, LM Studio, and Ollama concurrently (fast!)
        probes = [
            ("hermes", "Hermes", "hermes", hermes_url, hermes_key, "hermes-agent",
             "~/.hermes/.env" if hermes_env else "localhost:8642"),
            ("local-8000", "Local Agent (8000)", "custom", "http://127.0.0.1:8000/v1", "", "", "localhost:8000"),
            ("local-3000", "Local Agent (3000)", "custom", "http://127.0.0.1:3000/v1", "", "", "localhost:3000"),
            ("lmstudio", "LM Studio", "lmstudio", "http://127.0.0.1:1234/v1", "", "", "localhost:1234"),
            ("ollama", "Ollama", "ollama", "http://127.0.0.1:11434/v1", "", "", "localhost:11434"),
        ]

        results = await asyncio.gather(
            *(_probe_openai_models(client, p[3], p[4]) for p in probes),
            return_exceptions=True,
        )

        for (aid, name, kind, url, key, default_model, source), res in zip(probes, results):
            if isinstance(res, Exception):
                continue
            ok, models = res
            if not ok:
                continue
            if kind in ("lmstudio", "ollama") and not models:
                continue  # Server is up, but no model is loaded
            chosen_model = default_model or (models[0] if models else "default")
            if kind == "hermes" and models:
                chosen_model = "hermes-agent" if "hermes-agent" in models else models[0]
            found.append(DiscoveredAgent(
                id=aid,
                name=f"{name} ({chosen_model})" if kind in ("lmstudio", "ollama") else name,
                kind=kind,
                url=url,
                model=chosen_model,
                api_key=key,
                reasoning_effort="low" if kind == "hermes" else "",
                source=source,
            ))

    # Append configured remote/fallback agent at the bottom if not already listed
    if fallback_cfg and fallback_cfg.url:
        if not any(a.url.rstrip("/") == fallback_cfg.url.rstrip("/") for a in found):
            found.append(DiscoveredAgent(
                id="configured",
                name=f"{fallback_cfg.name} (configured)",
                kind="configured",
                url=fallback_cfg.url,
                model=fallback_cfg.model,
                api_key=fallback_cfg.api_key,
                session_key=fallback_cfg.session_key,
                reasoning_effort=fallback_cfg.reasoning_effort,
                source="config.toml",
            ))

    return found
