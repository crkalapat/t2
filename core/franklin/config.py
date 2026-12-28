"""Configuration loader for Franklin Core (TOML + .env)."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path


def _load_dotenv(path: Path) -> None:
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


def _env(name: str) -> str:
    return os.environ.get(name, "").strip() if name else ""


def update_dotenv(path: Path, updates: dict[str, str]) -> None:
    """Set keys in a .env file, keeping comments and other lines. Values must be single-line."""
    lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    handled: set[str] = set()
    out: list[str] = []
    for raw in lines:
        line = raw.strip()
        if line and not line.startswith("#") and "=" in line:
            key = line.split("=", 1)[0].strip()
            if key in updates:
                if key not in handled:
                    out.append(f"{key}={updates[key]}")
                    handled.add(key)
                continue
        out.append(raw)
    for key, value in updates.items():
        if key not in handled:
            out.append(f"{key}={value}")
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


@dataclass
class OpenAILiveCfg:
    api_key_env: str = "OPENAI_API_KEY"
    url: str = "wss://api.openai.com/v1/live/sessions"
    model: str = "gpt-live-1.1"
    voice: str = "vesper"
    ack_delay_ms: int = 400

    @property
    def api_key(self) -> str:
        return _env(self.api_key_env)


@dataclass
class GeminiLiveCfg:
    api_key_env: str = "GEMINI_API_KEY"
    model: str = "gemini-4-live"
    voice: str = "en-us-cruz"
    end_silence_ms: int = 1500          # how long the user may pause before it counts as done talking
    language: str = "en-US"             # what the user speaks ("" = let the model guess)

    @property
    def api_key(self) -> str:
        return _env(self.api_key_env)


@dataclass
class DuplexCfg:
    provider: str = "openai_live"
    linger_s: float = 6.0
    standby_s: float = 0.0
    max_session_s: float = 600.0
    context_minutes: float = 10.0
    # T2's post-AEC mic reaches Core at -45 to -60 dBFS, too quiet for the live models. None brings the user's
    # voice to one level (audio_util.VoiceLevel); a number is a fixed boost
    mic_gain_db: float | None = None
    # Stop for anyone who talks over T2, not only for its name. Off: it turned T2 down for every noise (2026-12-28)
    talk_over: bool = False
    openai_live: OpenAILiveCfg = field(default_factory=OpenAILiveCfg)
    gemini_live: GeminiLiveCfg = field(default_factory=GeminiLiveCfg)


@dataclass
class AgentCfg:
    name: str = "Hermes"
    url: str = "http://127.0.0.1:8642/v1"
    api_key_env: str = "HERMES_API_KEY"
    model: str = "hermes-agent"
    session_key: str = "t2"
    reasoning_effort: str = "low"
    timeout_s: float = 600.0
    spoken_progress_s: float = 10.0

    @property
    def api_key(self) -> str:
        return _env(self.api_key_env)


@dataclass
class ClassicCfg:
    api_key_env: str = "OPENROUTER_API_KEY"
    stt_model: str = "openai/whisper-large-v3-turbo"
    stt_provider_order: list[str] = field(default_factory=lambda: ["groq"])
    tts_model: str = "microsoft/mai-voice-2.1-flash"
    tts_voice: str = "en-US-Grant:MAI-Voice-2.1-Flash"
    tts_sample_rate: int = 24000
    end_silence_s: float = 0.85

    @property
    def api_key(self) -> str:
        return _env(self.api_key_env)


@dataclass
class WakeCfg:
    stage2_enabled: bool = True
    models_dir: str = "models"
    oww_model: str = "franklin.onnx"
    oww_threshold: float = 0.60
    barge_in_threshold: float = 0.45
    oww_frames: int = 2
    sherpa_threshold: float = 0.30
    sherpa_boost: float = 0.50
    keyword_variants: list[str] = field(default_factory=lambda: ["Franken", "Franklyn", "Frankin#0.45"])
    speech_min_ms: int = 120
    speech_gain_db: float = 18.0
    save_clips_dir: str = ""
    recordings_dir: str = "~/t2-wakeword-data/user/raw"


@dataclass
class JuntoCfg:
    """An agent in the user's Junto hub that Franklin can hand requests to (e.g. their ChatGPT Dot)."""
    url: str = "http://127.0.0.1:8794"
    outpost_url: str = ""                 # Junto's always-on stand-in on this machine, if there is one
    token_env: str = "JUNTO_TOKEN"        # a paired device token for the hub; empty disables this
    agent_handle: str = "dot"
    agent_name: str = "Dot"               # how Franklin refers to it out loud
    timeout_s: float = 120.0
    live_status: bool = True              # T2's lights follow every agent working in Junto

    @property
    def token(self) -> str:
        return _env(self.token_env)


@dataclass
class CoreConfig:
    host: str = "0.0.0.0"
    port: int = 8790
    token_env: str = "T2_CORE_TOKEN"
    name: str = "Franklin"
    location: str = ""
    timezone: str = ""          # e.g. "America/Chicago"; empty finds it (franklin/clock.py)
    units: str = "imperial"
    extra_instructions: str = ""
    voice_mode: str = "duplex"
    duplex: DuplexCfg = field(default_factory=DuplexCfg)
    agent: AgentCfg = field(default_factory=AgentCfg)
    classic: ClassicCfg = field(default_factory=ClassicCfg)
    wake: WakeCfg = field(default_factory=WakeCfg)
    junto: JuntoCfg = field(default_factory=JuntoCfg)

    @property
    def token(self) -> str:
        return _env(self.token_env)


def load_config(path: str | Path | None = None) -> CoreConfig:
    cfg_path = Path(path) if path else Path("config.toml")
    _load_dotenv(cfg_path.parent / ".env")
    _load_dotenv(Path(".env"))

    data: dict = {}
    if cfg_path.is_file():
        data = tomllib.loads(cfg_path.read_text(encoding="utf-8"))

    srv = data.get("server", {})
    ast = data.get("assistant", {})
    vc = data.get("voice", {})
    dp = data.get("duplex", {})
    oa = dp.get("openai_live", {})
    gm = dp.get("gemini_live", {})
    ag = data.get("agent", {})
    cl = data.get("classic", {})
    wk = data.get("wake", {})
    jn = data.get("junto", {})

    return CoreConfig(
        host=srv.get("host", "0.0.0.0"),
        port=int(srv.get("port", 8790)),
        token_env=srv.get("token_env", "T2_CORE_TOKEN"),
        name=ast.get("name", "Franklin"),
        location=ast.get("location", ""),
        timezone=ast.get("timezone", ""),
        units=ast.get("units", "imperial"),
        extra_instructions=ast.get("extra_instructions", ""),
        voice_mode=os.environ.get("VOICE_MODE", vc.get("mode", "duplex")).strip(),
        duplex=DuplexCfg(
            provider=os.environ.get("DUPLEX_PROVIDER", dp.get("provider", "openai_live")).strip(),
            linger_s=float(dp.get("linger_s", 6.0)),
            standby_s=float(dp.get("standby_s", 0.0)),
            max_session_s=float(dp.get("max_session_s", 600.0)),
            context_minutes=float(dp.get("context_minutes", 10.0)),
            mic_gain_db=float(dp["mic_gain_db"]) if "mic_gain_db" in dp else None,
            talk_over=bool(dp.get("talk_over", False)),
            openai_live=OpenAILiveCfg(
                api_key_env=oa.get("api_key_env", "OPENAI_API_KEY"),
                url=oa.get("url", "wss://api.openai.com/v1/live/sessions"),
                model=oa.get("model", "gpt-live-1.1"),
                voice=oa.get("voice", "vesper"),
                ack_delay_ms=int(oa.get("ack_delay_ms", 400)),
            ),
            gemini_live=GeminiLiveCfg(
                api_key_env=gm.get("api_key_env", "GEMINI_API_KEY"),
                model=gm.get("model", "gemini-4-live"),
                voice=gm.get("voice", "en-us-cruz"),
                end_silence_ms=int(gm.get("end_silence_ms", 1500)),
                language=str(gm.get("language", "en-US")).strip(),
            ),
        ),
        agent=AgentCfg(
            name=ag.get("name", "Hermes"),
            url=ag.get("url", "http://127.0.0.1:8642/v1"),
            api_key_env=ag.get("api_key_env", "HERMES_API_KEY"),
            model=ag.get("model", "hermes-agent"),
            session_key=ag.get("session_key", "t2"),
            reasoning_effort=ag.get("reasoning_effort", "low"),
            timeout_s=float(ag.get("timeout_s", 600.0)),
            spoken_progress_s=float(ag.get("spoken_progress_s", 10.0)),
        ),
        classic=ClassicCfg(
            api_key_env=cl.get("api_key_env", "OPENROUTER_API_KEY"),
            stt_model=cl.get("stt_model", "openai/whisper-large-v3-turbo"),
            stt_provider_order=list(cl.get("stt_provider_order", ["groq"])),
            tts_model=cl.get("tts_model", "microsoft/mai-voice-2.1-flash"),
            tts_voice=cl.get("tts_voice", "en-US-Grant:MAI-Voice-2.1-Flash"),
            tts_sample_rate=int(cl.get("tts_sample_rate", 24000)),
            end_silence_s=float(cl.get("end_silence_s", 0.85)),
        ),
        wake=WakeCfg(
            stage2_enabled=bool(wk.get("stage2_enabled", True)),
            models_dir=wk.get("models_dir", "models"),
            oww_model=wk.get("oww_model", "franklin.onnx"),
            oww_threshold=float(wk.get("oww_threshold", 0.60)),
            barge_in_threshold=float(wk.get("barge_in_threshold", 0.45)),
            oww_frames=int(wk.get("oww_frames", 2)),
            sherpa_threshold=float(wk.get("sherpa_threshold", 0.30)),
            sherpa_boost=float(wk.get("sherpa_boost", 0.50)),
            keyword_variants=list(wk.get("keyword_variants", ["Franken", "Franklyn", "Frankin#0.45"])),
            speech_min_ms=int(wk.get("speech_min_ms", 120)),
            speech_gain_db=float(wk.get("speech_gain_db", 18.0)),
            save_clips_dir=wk.get("save_clips_dir", ""),
            recordings_dir=wk.get("recordings_dir", "~/t2-wakeword-data/user/raw"),
        ),
        junto=JuntoCfg(
            url=jn.get("url", "http://127.0.0.1:8794"),
            outpost_url=os.environ.get("JUNTO_OUTPOST_URL", "") or jn.get("outpost_url", ""),
            token_env=jn.get("token_env", "JUNTO_TOKEN"),
            agent_handle=jn.get("agent_handle", "dot"),
            agent_name=jn.get("agent_name", "Dot"),
            timeout_s=float(jn.get("timeout_s", 120.0)),
            live_status=bool(jn.get("live_status", True)),
        ),
    )
