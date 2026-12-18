"""Cross-platform configuration loader, Colab CLI discovery, and secure HF_TOKEN lookup."""

from __future__ import annotations

import json
import os
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PACKAGE_ROOT = Path(__file__).resolve().parent

VALID_GPUS = {"T4", "L4", "G4", "A100", "H100"}
VALID_TPUS = {"V5E1", "V6E1"}
VALID_AUTH_MODES = {"oauth2", "adc"}
VALID_BACKENDS = {"ltx25", "demo", "custom"}

# Smart fallback ladder when gpu="AUTO" (or when Colab returns HTTP 503 capacity errors)
DEFAULT_AUTO_GPU_LADDER: Tuple[Tuple[str, bool], ...] = (
    ("A100", True),
    ("A100", False),
    ("L4", True),
    ("L4", False),
    ("T4", True),
)


def _clean_env_val(raw: Optional[str]) -> Optional[str]:
    """Treat empty strings and unresolved `{{...}}` template literals as unset."""
    if raw is None:
        return None
    s = raw.strip()
    if not s:
        return None
    if s.startswith("{{") and s.endswith("}}"):
        return None
    return s


def _default_state_dir() -> Path:
    """Return a persistent, writable user state directory across macOS, Linux, and Windows."""
    if os.name == "nt":
        local_app = os.environ.get("LOCALAPPDATA")
        if local_app:
            return Path(local_app) / "colab-ltx25" / "state"
    xdg_state = os.environ.get("XDG_STATE_HOME")
    if xdg_state:
        return Path(os.path.expanduser(xdg_state)) / "colab-ltx25"
    return Path.home() / ".colab-ltx25" / "state"


def _default_output_dir() -> Path:
    """Return a user-friendly, always-writable default output directory."""
    return Path.home() / "colab-ltx25-outputs"


def normalize_gpu(gpu: Optional[str]) -> Optional[str]:
    """Validate and normalize a GPU name. Returns 'AUTO', a valid GPU, or None for CPU."""
    if gpu is None:
        return None
    cleaned = gpu.strip().upper()
    if not cleaned or cleaned in {"CPU", "NONE"}:
        return None
    if cleaned == "AUTO":
        return "AUTO"
    if cleaned not in VALID_GPUS:
        raise ValueError(
            f"Unsupported GPU '{gpu}'. Valid options: AUTO, {', '.join(sorted(VALID_GPUS))}, or CPU."
        )
    return cleaned


def normalize_tpu(tpu: Optional[str]) -> Optional[str]:
    """Validate and normalize a TPU name."""
    if tpu is None:
        return None
    cleaned = tpu.strip().upper()
    if not cleaned or cleaned == "NONE":
        return None
    if cleaned not in VALID_TPUS:
        raise ValueError(
            f"Unsupported TPU '{tpu}'. Valid options: {', '.join(sorted(VALID_TPUS))}."
        )
    return cleaned


def parse_gpu_ladder(raw: Optional[str]) -> Tuple[Tuple[str, bool], ...]:
    """Parse comma-separated fallback specs like 'H100,A100:hm,A100,L4:hm,T4:hm'."""
    cleaned = _clean_env_val(raw)
    if not cleaned:
        return DEFAULT_AUTO_GPU_LADDER
    ladder: List[Tuple[str, bool]] = []
    for item in cleaned.split(","):
        tok = item.strip()
        if not tok:
            continue
        if ":" in tok:
            gpu_part, flag_part = tok.split(":", 1)
            hm = flag_part.strip().lower() in {"1", "true", "hm", "high", "high-mem", "high_mem"}
        else:
            gpu_part, hm = tok, False
        norm = normalize_gpu(gpu_part)
        if norm and norm != "AUTO":
            ladder.append((norm, hm))
    return tuple(ladder) if ladder else DEFAULT_AUTO_GPU_LADDER


def discover_colab_bin(explicit: Optional[str] = None) -> str:
    """Locate the `colab` CLI executable across uvx venvs, macOS, Linux, and Windows."""
    candidates: List[str] = []

    exp = _clean_env_val(explicit)
    if exp:
        candidates.append(os.path.expanduser(exp))

    env_bin = _clean_env_val(os.environ.get("COLAB_BIN"))
    if env_bin:
        candidates.append(os.path.expanduser(env_bin))

    # 1. Bundled `google-colab-cli` installed right alongside this Python interpreter (uvx / venv)
    exe_dir = Path(sys.executable).resolve().parent
    exe_names = ("colab.exe", "colab.cmd", "colab") if os.name == "nt" else ("colab",)
    for name in exe_names:
        candidates.append(str(exe_dir / name))
        candidates.append(str(exe_dir / "Scripts" / name))

    # 2. PATH lookup
    which_hit = shutil.which("colab")
    if which_hit:
        candidates.append(which_hit)

    # 3. Standard user & package-manager locations (survives minimal GUI PATH)
    home = Path.home()
    if os.name == "nt":
        candidates.extend(
            [
                str(home / ".local" / "bin" / "colab.exe"),
                str(home / "AppData" / "Local" / "Programs" / "Python" / "Scripts" / "colab.exe"),
            ]
        )
    else:
        candidates.extend(
            [
                str(home / ".local" / "bin" / "colab"),
                "/opt/homebrew/bin/colab",
                "/usr/local/bin/colab",
                "/usr/bin/colab",
            ]
        )

    for path in candidates:
        if path and os.path.isfile(path) and (os.name == "nt" or os.access(path, os.X_OK)):
            return path

    raise FileNotFoundError(
        "Cannot find executable `colab` CLI. Install via `uv tool install google-colab-cli` "
        "(or run this service via `uvx`, which bundles google-colab-cli automatically), "
        "or set COLAB_BIN to its absolute path."
    )


def discover_hf_token(explicit_file: Optional[Path] = None) -> Optional[str]:
    """Locate a local Hugging Face token without ever printing or persisting it."""
    for env_key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        val = _clean_env_val(os.environ.get(env_key))
        if val:
            return val

    candidate_files: List[Path] = []
    if explicit_file is not None:
        candidate_files.append(explicit_file)
    env_token_file = _clean_env_val(os.environ.get("HF_TOKEN_FILE"))
    if env_token_file:
        candidate_files.append(Path(os.path.expanduser(env_token_file)))

    hf_home = _clean_env_val(os.environ.get("HF_HOME"))
    if hf_home:
        candidate_files.append(Path(os.path.expanduser(hf_home)) / "token")
    candidate_files.append(Path.home() / ".cache" / "huggingface" / "token")

    for path in candidate_files:
        try:
            if path.is_file():
                token = path.read_text(encoding="utf-8").strip()
                if token:
                    return token
        except OSError:
            continue
    return None


@dataclass
class BridgeConfig:
    """Runtime settings for the universal Colab LTX-2.5 bridge."""

    colab_bin: Optional[str] = None
    session_name: str = "colab-ltx25"
    gpu: Optional[str] = "AUTO"
    tpu: Optional[str] = None
    high_mem: bool = True
    gpu_fallback_ladder: Tuple[Tuple[str, bool], ...] = DEFAULT_AUTO_GPU_LADDER
    auth_mode: str = "oauth2"
    colab_state_config: Optional[str] = None
    hf_token_file: Optional[Path] = None
    output_dir: Path = field(default_factory=_default_output_dir)
    state_dir: Path = field(default_factory=_default_state_dir)
    worker_script: Path = field(default_factory=lambda: PACKAGE_ROOT / "remote_worker.py")
    requirements_file: Optional[Path] = field(
        default_factory=lambda: PACKAGE_ROOT / "remote_requirements.txt"
    )
    remote_root: str = "/content/colab_ltx25_worker"
    backend: str = "ltx25"
    exec_idle_timeout: float = 600.0
    job_wall_timeout: float = 3600.0
    control_timeout: float = 180.0
    auto_start: bool = True
    auto_install_requirements: bool = False
    default_params: Dict[str, Any] = field(default_factory=dict)

    def resolve_colab_bin(self) -> str:
        return discover_colab_bin(self.colab_bin)

    def resolve_hf_token(self) -> Optional[str]:
        return discover_hf_token(self.hf_token_file)

    def validate(self) -> "BridgeConfig":
        self.gpu = normalize_gpu(self.gpu)
        self.tpu = normalize_tpu(self.tpu)
        if self.gpu and self.gpu != "AUTO" and self.tpu:
            raise ValueError("Cannot specify both `gpu` and `tpu` at the same time.")
        if self.auth_mode not in VALID_AUTH_MODES:
            raise ValueError(
                f"Invalid auth_mode '{self.auth_mode}'. Must be one of: {', '.join(sorted(VALID_AUTH_MODES))}."
            )
        if self.backend not in VALID_BACKENDS:
            raise ValueError(
                f"Invalid backend '{self.backend}'. Must be one of: {', '.join(sorted(VALID_BACKENDS))}."
            )
        if not self.session_name or not self.session_name.strip():
            raise ValueError("`session_name` cannot be empty.")
        self.session_name = self.session_name.strip()
        if not self.remote_root.startswith("/"):
            raise ValueError("`remote_root` must be an absolute path on the Colab VM.")
        self.remote_root = self.remote_root.rstrip("/")
        if self.exec_idle_timeout < 0:
            raise ValueError("`exec_idle_timeout` must be >= 0 (0 means no idle limit).")
        if self.job_wall_timeout <= 0:
            raise ValueError("`job_wall_timeout` must be > 0.")
        if self.requirements_file is not None and not self.requirements_file.is_file():
            self.requirements_file = None
        return self


def _parse_bool(value: Any, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    cleaned = _clean_env_val(str(value))
    if cleaned is None:
        return default
    s = cleaned.lower()
    if s in {"1", "true", "yes", "on"}:
        return True
    if s in {"0", "false", "no", "off"}:
        return False
    return default


def _resolve_path(raw: str, base_dir: Path) -> Path:
    expanded = Path(os.path.expanduser(raw))
    if expanded.is_absolute():
        return expanded
    return (base_dir / expanded).resolve()


def load_config(config_path: Optional[str] = None) -> BridgeConfig:
    """Load config with precedence: env vars > config file > universal defaults."""
    cfg = BridgeConfig()

    chosen_file: Optional[Path] = None
    explicit_cfg = _clean_env_val(config_path)
    if explicit_cfg:
        chosen_file = Path(os.path.expanduser(explicit_cfg)).resolve()
        if not chosen_file.is_file():
            raise FileNotFoundError(f"Config file not found: {chosen_file}")
    else:
        for env_key in ("COLAB_LTX25_CONFIG", "LIBTV_COLAB_CONFIG"):
            env_cfg = _clean_env_val(os.environ.get(env_key))
            if env_cfg:
                chosen_file = Path(os.path.expanduser(env_cfg)).resolve()
                if not chosen_file.is_file():
                    raise FileNotFoundError(
                        f"Config file from {env_key} not found: {chosen_file}"
                    )
                break
        if chosen_file is None:
            user_cfg = Path.home() / ".colab-ltx25" / "config.json"
            if user_cfg.is_file():
                chosen_file = user_cfg

    base_dir = chosen_file.parent if chosen_file else Path.cwd()

    if chosen_file:
        with chosen_file.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict):
            raise ValueError(f"Config file must contain a JSON object: {chosen_file}")

        if data.get("colab_bin"):
            cfg.colab_bin = str(data["colab_bin"])
        if data.get("session_name"):
            cfg.session_name = str(data["session_name"])
        if "gpu" in data:
            cfg.gpu = data["gpu"]
        if "tpu" in data:
            cfg.tpu = data["tpu"]
        if "high_mem" in data:
            cfg.high_mem = _parse_bool(data["high_mem"], cfg.high_mem)
        if data.get("gpu_fallback_ladder"):
            cfg.gpu_fallback_ladder = parse_gpu_ladder(str(data["gpu_fallback_ladder"]))
        if data.get("auth_mode"):
            cfg.auth_mode = str(data["auth_mode"]).strip().lower()
        if data.get("colab_state_config"):
            cfg.colab_state_config = str(_resolve_path(str(data["colab_state_config"]), base_dir))
        if data.get("hf_token_file"):
            cfg.hf_token_file = _resolve_path(str(data["hf_token_file"]), base_dir)
        if data.get("output_dir"):
            cfg.output_dir = _resolve_path(str(data["output_dir"]), base_dir)
        if data.get("state_dir"):
            cfg.state_dir = _resolve_path(str(data["state_dir"]), base_dir)
        if data.get("worker_script"):
            cfg.worker_script = _resolve_path(str(data["worker_script"]), base_dir)
        if data.get("requirements_file"):
            cfg.requirements_file = _resolve_path(str(data["requirements_file"]), base_dir)
        if data.get("remote_root"):
            cfg.remote_root = str(data["remote_root"])
        if data.get("backend"):
            cfg.backend = str(data["backend"]).strip()
        if data.get("exec_idle_timeout") is not None:
            cfg.exec_idle_timeout = float(data["exec_idle_timeout"])
        if data.get("job_wall_timeout") is not None:
            cfg.job_wall_timeout = float(data["job_wall_timeout"])
        if data.get("control_timeout") is not None:
            cfg.control_timeout = float(data["control_timeout"])
        if "auto_start" in data:
            cfg.auto_start = _parse_bool(data["auto_start"], cfg.auto_start)
        if "auto_install_requirements" in data:
            cfg.auto_install_requirements = _parse_bool(
                data["auto_install_requirements"], cfg.auto_install_requirements
            )
        if isinstance(data.get("default_params"), dict):
            cfg.default_params = dict(data["default_params"])

    # Environment variable overrides (Avemo configSchema/secretsSchema inject here)
    if _clean_env_val(os.environ.get("COLAB_BIN")):
        cfg.colab_bin = _clean_env_val(os.environ.get("COLAB_BIN"))
    if _clean_env_val(os.environ.get("COLAB_SESSION")):
        cfg.session_name = _clean_env_val(os.environ.get("COLAB_SESSION")) or cfg.session_name
    if _clean_env_val(os.environ.get("COLAB_GPU")) is not None:
        cfg.gpu = _clean_env_val(os.environ.get("COLAB_GPU"))
    if _clean_env_val(os.environ.get("COLAB_TPU")) is not None:
        cfg.tpu = _clean_env_val(os.environ.get("COLAB_TPU"))
    if _clean_env_val(os.environ.get("COLAB_HIGH_MEM")) is not None:
        cfg.high_mem = _parse_bool(os.environ.get("COLAB_HIGH_MEM"), cfg.high_mem)
    if _clean_env_val(os.environ.get("COLAB_GPU_FALLBACK_ORDER")):
        cfg.gpu_fallback_ladder = parse_gpu_ladder(os.environ.get("COLAB_GPU_FALLBACK_ORDER"))
    if _clean_env_val(os.environ.get("COLAB_AUTH_MODE")):
        cfg.auth_mode = (_clean_env_val(os.environ.get("COLAB_AUTH_MODE")) or "oauth2").lower()
    if _clean_env_val(os.environ.get("COLAB_STATE_CONFIG")):
        cfg.colab_state_config = os.path.expanduser(
            _clean_env_val(os.environ.get("COLAB_STATE_CONFIG")) or ""
        )
    if _clean_env_val(os.environ.get("HF_TOKEN_FILE")):
        cfg.hf_token_file = Path(
            os.path.expanduser(_clean_env_val(os.environ.get("HF_TOKEN_FILE")) or "")
        ).resolve()

    out_dir_env = _clean_env_val(os.environ.get("COLAB_OUTPUT_DIR")) or _clean_env_val(
        os.environ.get("LIBTV_OUTPUT_DIR")
    )
    if out_dir_env:
        cfg.output_dir = Path(os.path.expanduser(out_dir_env)).resolve()

    if _clean_env_val(os.environ.get("COLAB_STATE_DIR")):
        cfg.state_dir = Path(
            os.path.expanduser(_clean_env_val(os.environ.get("COLAB_STATE_DIR")) or "")
        ).resolve()
    if _clean_env_val(os.environ.get("COLAB_REMOTE_ROOT")):
        cfg.remote_root = _clean_env_val(os.environ.get("COLAB_REMOTE_ROOT")) or cfg.remote_root
    if _clean_env_val(os.environ.get("COLAB_WORKER_SCRIPT")):
        cfg.worker_script = Path(
            os.path.expanduser(_clean_env_val(os.environ.get("COLAB_WORKER_SCRIPT")) or "")
        ).resolve()
    if _clean_env_val(os.environ.get("COLAB_REQUIREMENTS_FILE")):
        cfg.requirements_file = Path(
            os.path.expanduser(_clean_env_val(os.environ.get("COLAB_REQUIREMENTS_FILE")) or "")
        ).resolve()
    if _clean_env_val(os.environ.get("COLAB_WORKER_BACKEND")):
        cfg.backend = _clean_env_val(os.environ.get("COLAB_WORKER_BACKEND")) or cfg.backend
    if _clean_env_val(os.environ.get("COLAB_EXEC_IDLE_TIMEOUT")):
        cfg.exec_idle_timeout = float(
            _clean_env_val(os.environ.get("COLAB_EXEC_IDLE_TIMEOUT")) or cfg.exec_idle_timeout
        )
    if _clean_env_val(os.environ.get("COLAB_JOB_WALL_TIMEOUT")):
        cfg.job_wall_timeout = float(
            _clean_env_val(os.environ.get("COLAB_JOB_WALL_TIMEOUT")) or cfg.job_wall_timeout
        )
    if _clean_env_val(os.environ.get("COLAB_AUTO_START")) is not None:
        cfg.auto_start = _parse_bool(os.environ.get("COLAB_AUTO_START"), cfg.auto_start)
    if _clean_env_val(os.environ.get("COLAB_AUTO_INSTALL_REQUIREMENTS")) is not None:
        cfg.auto_install_requirements = _parse_bool(
            os.environ.get("COLAB_AUTO_INSTALL_REQUIREMENTS"),
            cfg.auto_install_requirements,
        )

    return cfg.validate()
