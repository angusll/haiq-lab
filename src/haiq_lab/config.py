"""Application configuration and security/pipeline defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
STATIC_DIR = Path(__file__).resolve().parent / "static"


def _env_first(*names: str, default: str = "") -> str:
    for name in names:
        raw = os.environ.get(name, "").strip()
        if raw:
            return raw
    return default


def _parse_allowed_local_dirs() -> tuple[Path, ...]:
    raw = _env_first("HAIQ_ALLOWED_LOCAL_DIRS", "VBALL_ALLOWED_LOCAL_DIRS")
    if raw:
        parts = [Path(p).resolve() for p in raw.split(os.pathsep) if p.strip()]
        if parts:
            return tuple(parts)
    return (PROJECT_ROOT.resolve(), Path.home().resolve())


def _parse_bind_host() -> str:
    return _env_first("HAIQ_HOST", "VBALL_HOST", default="127.0.0.1")


def _parse_default_port() -> int:
    raw = _env_first("HAIQ_PORT", "VBALL_PORT")
    if not raw:
        return 8081
    try:
        port = int(raw)
    except ValueError as exc:
        raise ValueError(f"Invalid HAIQ_PORT value: {raw!r} (must be an integer 1..65535)") from exc
    if not (1 <= port <= 65535):
        raise ValueError(f"Invalid HAIQ_PORT value: {port} (must be between 1 and 65535)")
    return port


@dataclass(frozen=True)
class AppConfig:
    data_dir: Path = field(
        default_factory=lambda: Path(_env_first("HAIQ_DATA_DIR", "VBALL_DATA_DIR", default=str(PROJECT_ROOT / "data"))).resolve()
    )
    models_dir: Path = field(
        default_factory=lambda: Path(_env_first("HAIQ_MODELS_DIR", "VBALL_MODELS_DIR", default=str(PROJECT_ROOT / "models"))).resolve()
    )
    secret_file: Path = field(
        default_factory=lambda: Path(_env_first("HAIQ_SECRET_FILE", "VBALL_SECRET_FILE", default=str(PROJECT_ROOT / ".haiq_secret"))).resolve()
    )
    allowed_local_dirs: tuple[Path, ...] = field(default_factory=_parse_allowed_local_dirs)
    max_upload_bytes: int = int(_env_first("HAIQ_MAX_UPLOAD_BYTES", "VBALL_MAX_UPLOAD_BYTES", default=str(2 * 1024 * 1024 * 1024)))
    allowed_extensions: frozenset[str] = frozenset({".mp4", ".mov", ".mkv", ".avi"})
    short_clip_max_sec: float = 20.0
    auto_analyse_max_sec: float = 120.0
    default_net_height_m: float = 2.43
    net_width_m: float = 9.0
    bind_host: str = field(default_factory=_parse_bind_host)
    default_port: int = field(default_factory=_parse_default_port)
    session_ttl_seconds: int = 28800
    rate_limit_requests: int = 300
    rate_limit_window_s: float = 60.0

    @property
    def sessions_dir(self) -> Path:
        return self.data_dir / "sessions"

    @property
    def serve_sessions_dir(self) -> Path:
        return self.data_dir / "serve_sessions"


DEFAULT_CONFIG = AppConfig()
