"""Cross-platform local client wrapping `google-colab-cli` for persistent GPU LTX-2.5 inference."""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Tuple

from .config import BridgeConfig, normalize_gpu, normalize_tpu

try:
    import fcntl  # type: ignore
except ImportError:  # Windows
    fcntl = None  # type: ignore

try:
    import msvcrt  # type: ignore
except ImportError:
    msvcrt = None  # type: ignore

RESULT_SENTINEL = "__COLAB_LTX25_RESULT_JSON__:"
_LEGACY_SENTINEL = "__LIBTV_RESULT_JSON__:"

_STALE_SESSION_PATTERNS = (
    "session not found",
    "no active session",
    "assignment not found",
    "kernel not found",
    "runtime not found",
    "runtime disconnected",
    "kernel died",
    "websocketconnectionclosedexception",
    "connection is already closed",
)

_CAPACITY_503_PATTERNS = (
    "http 503",
    "503",
    "temporarily unavailable",
    "no backend",
    "capacity",
    "unable to assign",
)

_TRANSIENT_NET_PATTERNS = (
    "connectionreseterror",
    "connection aborted",
    "connection reset by peer",
    "remotedisconnected",
    "ssleoferror",
    "unexpected eof while reading",
    "proxyerror",
    "tunnel connection failed",
)

_AUTH_ERR_PATTERNS = (
    "401",
    "403",
    "unauthorized",
    "unauthenticated",
    "invalid_grant",
    "refresherror",
    "credentials",
    "not logged in",
    "oauth",
)

# Static snippet executed inside the persistent Colab kernel.
# Reads COLAB_LTX25_JOB_PATH + COLAB_LTX25_REMOTE_ROOT from os.environ (never interpolates user text).
_REMOTE_DISPATCH_SNIPPET = """\
import importlib, os, sys
_root = os.environ["COLAB_LTX25_REMOTE_ROOT"]
if _root not in sys.path:
    sys.path.insert(0, _root)
_worker_file = os.path.join(_root, "worker.py")
_stat = os.stat(_worker_file)
_sig = (_stat.st_mtime_ns, _stat.st_size)
if "worker" in sys.modules:
    import worker
    if getattr(worker, "__colab_ltx25_file_sig__", None) != _sig:
        worker = importlib.reload(worker)
else:
    import worker
worker.__colab_ltx25_file_sig__ = _sig
worker.main_from_env()
"""


class ColabBridgeError(RuntimeError):
    """Raised when a Colab CLI or remote inference operation fails."""

    def __init__(
        self,
        message: str,
        *,
        returncode: Optional[int] = None,
        stdout: str = "",
        stderr: str = "",
        remote_traceback: str = "",
    ) -> None:
        super().__init__(message)
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr
        self.remote_traceback = remote_traceback


@dataclass
class CommandResult:
    returncode: int
    stdout: str
    stderr: str


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _sanitize_slug(text: str, max_len: int = 32) -> str:
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", text).strip("_")
    return slug[:max_len] or "gen"


def _extract_sentinel_json(stdout: str) -> Optional[Dict[str, Any]]:
    """Find the last result sentinel JSON line in remote stdout."""
    for line in reversed(stdout.splitlines()):
        stripped = line.strip()
        for sentinel in (RESULT_SENTINEL, _LEGACY_SENTINEL):
            if stripped.startswith(sentinel):
                return json.loads(stripped[len(sentinel) :])
    return None


def _looks_like_stale_session(text: str) -> bool:
    low = text.lower()
    return any(pat in low for pat in _STALE_SESSION_PATTERNS)


def _looks_like_capacity_503(text: str) -> bool:
    low = text.lower()
    return any(pat in low for pat in _CAPACITY_503_PATTERNS)


def _looks_like_transient_network_error(text: str) -> bool:
    low = text.lower()
    return any(pat in low for pat in _TRANSIENT_NET_PATTERNS)


def _looks_like_auth_error(text: str) -> bool:
    low = text.lower()
    return any(pat in low for pat in _AUTH_ERR_PATTERNS)


def _redact_args(args: List[str]) -> str:
    """Redact secret env values (such as HF_TOKEN) before formatting diagnostics."""
    safe: List[str] = []
    for arg in args:
        if "=" in arg:
            k, _ = arg.split("=", 1)
            if any(tok in k.upper() for tok in ("TOKEN", "SECRET", "KEY", "PASSWORD")):
                safe.append(f"{k}=<REDACTED>")
                continue
        safe.append(arg)
    return " ".join(safe)


class ColabBridgeClient:
    """Manages a persistent Colab GPU session and runs LTX-2.5 inference jobs."""

    def __init__(self, config: BridgeConfig) -> None:
        self.config = config
        self._colab_bin: Optional[str] = None

    @property
    def colab_bin(self) -> str:
        if self._colab_bin is None:
            self._colab_bin = self.config.resolve_colab_bin()
        return self._colab_bin

    def _base_cmd(self) -> List[str]:
        cmd = [self.colab_bin]
        if self.config.auth_mode:
            cmd.extend(["--auth", self.config.auth_mode])
        if self.config.colab_state_config:
            cmd.extend(["--config", self.config.colab_state_config])
        return cmd

    def _subprocess_env(self) -> Dict[str, str]:
        env = dict(os.environ)
        env["PYTHONUNBUFFERED"] = "1"
        extra_dirs = [str(Path(sys.executable).resolve().parent)]
        if os.name != "nt":
            extra_dirs.extend(
                [
                    str(Path.home() / ".local" / "bin"),
                    "/opt/homebrew/bin",
                    "/usr/local/bin",
                ]
            )
        else:
            extra_dirs.append(str(Path.home() / ".local" / "bin"))
        path_parts = env.get("PATH", "").split(os.pathsep) if env.get("PATH") else []
        for extra in extra_dirs:
            if extra and extra not in path_parts:
                path_parts.insert(0, extra)
        env["PATH"] = os.pathsep.join(path_parts)
        return env

    def _run_colab(
        self,
        args: List[str],
        *,
        stdin_text: Optional[str] = None,
        timeout: Optional[float] = None,
        check: bool = True,
        retry_transient: bool = False,
    ) -> CommandResult:
        cmd = self._base_cmd() + args
        effective_timeout = timeout if timeout is not None else self.config.control_timeout
        max_attempts = 3 if retry_transient else 1
        res = CommandResult(returncode=1, stdout="", stderr="")
        for attempt in range(max_attempts):
            try:
                run_kwargs: Dict[str, Any] = {
                    "capture_output": True,
                    "text": True,
                    "timeout": effective_timeout,
                    "env": self._subprocess_env(),
                    "check": False,
                }
                if stdin_text is not None:
                    run_kwargs["input"] = stdin_text
                else:
                    # Critical for stdio MCP servers: never inherit parent JSON-RPC stdin!
                    run_kwargs["stdin"] = subprocess.DEVNULL
                proc = subprocess.run(cmd, **run_kwargs)
            except subprocess.TimeoutExpired as exc:
                raise ColabBridgeError(
                    f"Colab CLI command timed out after {effective_timeout:.0f}s: {_redact_args(args)}",
                    stdout=(exc.stdout or "") if isinstance(exc.stdout, str) else "",
                    stderr=(exc.stderr or "") if isinstance(exc.stderr, str) else "",
                ) from exc

            res = CommandResult(
                returncode=proc.returncode,
                stdout=proc.stdout or "",
                stderr=proc.stderr or "",
            )
            if res.returncode == 0:
                return res
            if (
                attempt + 1 < max_attempts
                and _looks_like_transient_network_error(f"{res.stdout}\n{res.stderr}")
            ):
                time.sleep(1.5 * (attempt + 1))
                continue
            break

        if check and res.returncode != 0:
            detail = res.stderr.strip() or res.stdout.strip() or f"exit code {res.returncode}"
            raise ColabBridgeError(
                f"Colab CLI failed ({_redact_args(args)}): {detail}",
                returncode=res.returncode,
                stdout=res.stdout,
                stderr=res.stderr,
            )
        return res

    @contextlib.contextmanager
    def _session_lock(self, session_name: str) -> Iterator[None]:
        """Cross-platform file lock serializing calls to the same Colab session."""
        self.config.state_dir.mkdir(parents=True, exist_ok=True)
        lock_file = self.config.state_dir / f"session_{_sanitize_slug(session_name, 48)}.lock"
        with lock_file.open("a+b") as fh:
            if fcntl is not None:
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            elif msvcrt is not None:
                fh.seek(0)
                if lock_file.stat().st_size == 0:
                    fh.write(b"\0")
                    fh.flush()
                    fh.seek(0)
                locked = False
                for _ in range(600):
                    try:
                        msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                        locked = True
                        break
                    except OSError:
                        time.sleep(0.2)
                try:
                    yield
                finally:
                    if locked:
                        fh.seek(0)
                        try:
                            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                        except OSError:
                            pass
            else:
                yield

    def _sync_state_file(self, session_name: str) -> Path:
        self.config.state_dir.mkdir(parents=True, exist_ok=True)
        return self.config.state_dir / f"sync_{_sanitize_slug(session_name, 48)}.json"

    def _read_sync_state(self, session_name: str) -> Dict[str, Any]:
        path = self._sync_state_file(session_name)
        if not path.is_file():
            return {}
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def _write_sync_state(self, session_name: str, data: Dict[str, Any]) -> None:
        path = self._sync_state_file(session_name)
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    def _clear_sync_state(self, session_name: str) -> None:
        path = self._sync_state_file(session_name)
        if path.is_file():
            path.unlink()

    # ------------------------------------------------------------------
    # Public inspection & lifecycle methods
    # ------------------------------------------------------------------

    def doctor(self) -> Dict[str, Any]:
        """Verify local `colab` CLI, Colab auth, Compute Units quota, HF_TOKEN, and worker."""
        report: Dict[str, Any] = {
            "ok": True,
            "colab_bin": None,
            "colab_version": None,
            "worker_script": str(self.config.worker_script),
            "worker_script_exists": self.config.worker_script.is_file(),
            "output_dir": str(self.config.output_dir),
            "state_dir": str(self.config.state_dir),
            "default_session": self.config.session_name,
            "default_gpu": self.config.gpu or "CPU",
            "default_high_mem": self.config.high_mem,
            "default_backend": self.config.backend,
            "auth_mode": self.config.auth_mode,
            "hf_token_configured": bool(self.config.resolve_hf_token()),
            "sessions_output": "",
            "usage_output": "",
            "errors": [],
            "warnings": [],
            "setup_steps": [],
        }
        if self.config.backend == "ltx25" and not report["hf_token_configured"]:
            report["warnings"].append(
                "HF_TOKEN is not configured locally (checked HF_TOKEN env and ~/.cache/huggingface/token). "
                "Lightricks/LTX-2.5 is a gated Hugging Face repository."
            )
            report["setup_steps"].append(
                "Accept license at https://huggingface.co/Lightricks/LTX-2.5 and set `hfToken` in your "
                "Avemo service secrets (or export HF_TOKEN / save to ~/.cache/huggingface/token)."
            )

        try:
            report["colab_bin"] = self.colab_bin
        except Exception as exc:
            report["ok"] = False
            report["errors"].append(str(exc))
            report["setup_steps"].append("Install uv (`https://docs.astral.sh/uv/`) or `uv tool install google-colab-cli`.")
            return report

        if not report["worker_script_exists"]:
            report["ok"] = False
            report["errors"].append(f"Worker script not found: {self.config.worker_script}")

        ver = self._run_colab(["version"], check=False, timeout=20)
        if ver.returncode == 0:
            report["colab_version"] = ver.stdout.strip() or ver.stderr.strip()
        else:
            report["ok"] = False
            report["errors"].append(
                f"`colab version` failed: {ver.stderr.strip() or ver.stdout.strip()}"
            )

        sess = self._run_colab(["sessions"], check=False, timeout=30, retry_transient=True)
        report["sessions_output"] = (sess.stdout + "\n" + sess.stderr).strip()
        if sess.returncode != 0:
            report["ok"] = False
            combined_sess = report["sessions_output"]
            if _looks_like_transient_network_error(combined_sess) or "connectionerror" in combined_sess.lower():
                report["errors"].append(
                    "Network/proxy error while reaching Google Colab (`colab sessions`). Check network or proxy settings."
                )
            elif _looks_like_auth_error(combined_sess) or "eof" in combined_sess.lower():
                report["errors"].append(
                    "Google Colab CLI is not authenticated on this machine."
                )
                report["setup_steps"].append(
                    "Run `uvx --from google-colab-cli colab --auth oauth2 sessions` once in an interactive terminal "
                    "to complete Google browser OAuth sign-in."
                )
            else:
                report["errors"].append(
                    "`colab sessions` failed. Inspect `sessions_output` for details."
                )
                report["setup_steps"].append(
                    "If this is a fresh machine, run `uvx --from google-colab-cli colab --auth oauth2 sessions` "
                    "in a terminal to sign in to Google Colab."
                )

        usage = self._run_colab(["usage"], check=False, timeout=30, retry_transient=True)
        if usage.returncode == 0:
            report["usage_output"] = (usage.stdout + "\n" + usage.stderr).strip()

        return report

    def list_sessions(self) -> Dict[str, Any]:
        res = self._run_colab(["sessions"], timeout=30, retry_transient=True)
        return {
            "ok": True,
            "output": (res.stdout + ("\n" + res.stderr if res.stderr.strip() else "")).strip(),
        }

    def session_exists(self, session_name: Optional[str] = None) -> bool:
        name = session_name or self.config.session_name
        res = self._run_colab(["status", "-s", name], check=False, timeout=30, retry_transient=True)
        combined = f"{res.stdout}\n{res.stderr}"
        if res.returncode != 0 or _looks_like_stale_session(combined):
            return False
        return True

    def status(
        self,
        session_name: Optional[str] = None,
        *,
        include_usage: bool = True,
        probe_remote: bool = False,
    ) -> Dict[str, Any]:
        name = session_name or self.config.session_name
        res = self._run_colab(["status", "-s", name], check=False, timeout=30, retry_transient=True)
        combined = (res.stdout + ("\n" + res.stderr if res.stderr.strip() else "")).strip()
        active = res.returncode == 0 and not _looks_like_stale_session(combined)

        out: Dict[str, Any] = {
            "ok": True,
            "session": name,
            "active": active,
            "status_output": combined,
            "default_gpu": self.config.gpu or "CPU",
            "default_backend": self.config.backend,
            "output_dir": str(self.config.output_dir),
        }
        if include_usage:
            usage = self._run_colab(["usage"], check=False, timeout=30, retry_transient=True)
            if usage.returncode == 0:
                out["usage_output"] = (usage.stdout + "\n" + usage.stderr).strip()

        if active and probe_remote:
            try:
                out["remote_probe"] = self._execute_worker_action(
                    session_name=name,
                    job={"action": "probe"},
                    wall_timeout=60.0,
                )
            except Exception as exc:
                out["remote_probe_error"] = str(exc)

        return out

    def _provision_new_vm(
        self,
        *,
        name: str,
        gpu: Optional[str],
        tpu: Optional[str],
        high_mem: bool,
    ) -> Tuple[str, List[Dict[str, Any]]]:
        """Provision a new Colab VM, walking the smart fallback ladder when gpu=='AUTO'."""
        attempts_log: List[Dict[str, Any]] = []
        if tpu:
            args = ["new", "-s", name, "--tpu", tpu]
            if high_mem:
                args.append("--high-mem")
            self._run_colab(args, timeout=max(self.config.control_timeout, 300.0))
            attempts_log.append({"target": f"TPU:{tpu}", "high_mem": high_mem, "ok": True})
            return f"TPU:{tpu}", attempts_log

        if gpu == "AUTO":
            candidates = list(self.config.gpu_fallback_ladder)
        elif gpu is None:
            candidates = [(None, high_mem)]
        else:
            candidates = [(gpu, high_mem)]

        last_exc: Optional[ColabBridgeError] = None
        for cand_gpu, cand_hm in candidates:
            args = ["new", "-s", name]
            if cand_gpu:
                args.extend(["--gpu", cand_gpu])
            if cand_hm:
                args.append("--high-mem")
            try:
                self._run_colab(args, timeout=max(self.config.control_timeout, 300.0))
                label = cand_gpu or "CPU"
                attempts_log.append({"gpu": label, "high_mem": cand_hm, "ok": True})
                return label, attempts_log
            except ColabBridgeError as exc:
                last_exc = exc
                combined = f"{exc}\n{exc.stdout}\n{exc.stderr}"
                attempts_log.append(
                    {
                        "gpu": cand_gpu or "CPU",
                        "high_mem": cand_hm,
                        "ok": False,
                        "error": str(exc)[:260],
                    }
                )
                if gpu == "AUTO" and _looks_like_capacity_503(combined):
                    time.sleep(2.0)
                    continue
                raise

        raise last_exc or ColabBridgeError(
            "Failed to allocate any Colab GPU across fallback ladder."
        )

    def start_session(
        self,
        *,
        session_name: Optional[str] = None,
        gpu: Optional[str] = None,
        tpu: Optional[str] = None,
        high_mem: Optional[bool] = None,
        install_requirements: Optional[bool] = None,
        warmup: bool = False,
        backend: Optional[str] = None,
        params: Optional[Dict[str, Any]] = None,
        force_recreate: bool = False,
    ) -> Dict[str, Any]:
        """Ensure a persistent Colab session is running and worker.py is synced."""
        name = session_name or self.config.session_name
        chosen_gpu = normalize_gpu(gpu) if gpu is not None else self.config.gpu
        chosen_tpu = normalize_tpu(tpu) if tpu is not None else self.config.tpu
        chosen_high_mem = self.config.high_mem if high_mem is None else high_mem
        chosen_install = (
            self.config.auto_install_requirements
            if install_requirements is None
            else install_requirements
        )
        chosen_backend = backend or self.config.backend

        with self._session_lock(name):
            return self._start_session_unlocked(
                name=name,
                gpu=chosen_gpu,
                tpu=chosen_tpu,
                high_mem=chosen_high_mem,
                install_requirements=chosen_install,
                warmup=warmup,
                backend=chosen_backend,
                params=params or {},
                force_recreate=force_recreate,
            )

    def _start_session_unlocked(
        self,
        *,
        name: str,
        gpu: Optional[str],
        tpu: Optional[str],
        high_mem: bool,
        install_requirements: bool,
        warmup: bool,
        backend: str,
        params: Dict[str, Any],
        force_recreate: bool,
    ) -> Dict[str, Any]:
        t0 = time.time()
        created = False
        allocated_gpu = gpu or ("TPU:" + tpu if tpu else "CPU")
        allocation_attempts: List[Dict[str, Any]] = []

        if force_recreate and self.session_exists(name):
            self._run_colab(["stop", "-s", name], check=False, timeout=60)
            self._clear_sync_state(name)

        if not self.session_exists(name):
            allocated_gpu, allocation_attempts = self._provision_new_vm(
                name=name, gpu=gpu, tpu=tpu, high_mem=high_mem
            )
            self._clear_sync_state(name)
            created = True

        self._ensure_remote_dirs_and_worker(name, force=created)

        installed_reqs = False
        if install_requirements and self.config.requirements_file:
            installed_reqs = self._install_requirements_unlocked(
                name, self.config.requirements_file, force=created
            )

        warmup_result = None
        if warmup:
            merged_params = dict(self.config.default_params)
            merged_params.update(params)
            warmup_result = self._execute_worker_action(
                session_name=name,
                job={
                    "action": "warmup",
                    "backend": backend,
                    "params": merged_params,
                },
                wall_timeout=self.config.job_wall_timeout,
            )

        res: Dict[str, Any] = {
            "ok": True,
            "session": name,
            "created": created,
            "reused": not created,
            "gpu": allocated_gpu,
            "worker_synced": True,
            "requirements_installed": installed_reqs,
            "warmup": warmup_result,
            "elapsed_seconds": round(time.time() - t0, 3),
        }
        if allocation_attempts:
            res["allocation_attempts"] = allocation_attempts
        return res

    def install_packages(
        self,
        *,
        packages: Optional[List[str]] = None,
        requirements_file: Optional[str] = None,
        session_name: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Install pip packages into the active Colab VM."""
        name = session_name or self.config.session_name
        with self._session_lock(name):
            if not self.session_exists(name):
                raise ColabBridgeError(
                    f"Session '{name}' is not active. Start it first with `colab_start_session`."
                )
            args = ["install", "-s", name]
            if requirements_file:
                req_path = Path(os.path.expanduser(requirements_file)).resolve()
                if not req_path.is_file():
                    raise FileNotFoundError(f"Requirements file not found: {req_path}")
                args.extend(["-r", str(req_path)])
            if packages:
                args.extend(packages)
            if len(args) == 3:
                raise ValueError("Provide at least one package or a requirements_file.")
            res = self._run_colab(args, timeout=600)
            return {
                "ok": True,
                "session": name,
                "output": (res.stdout + "\n" + res.stderr).strip(),
            }

    def _install_requirements_unlocked(
        self, session_name: str, req_file: Path, *, force: bool = False
    ) -> bool:
        if not req_file.is_file():
            return False
        lines = [
            ln.strip()
            for ln in req_file.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#")
        ]
        if not lines:
            return False

        req_hash = _sha256_file(req_file)
        state = self._read_sync_state(session_name)
        if not force and state.get("requirements_sha256") == req_hash:
            return False

        self._run_colab(["install", "-s", session_name, "-r", str(req_file)], timeout=600)
        state["requirements_sha256"] = req_hash
        self._write_sync_state(session_name, state)
        return True

    def _ensure_remote_dirs_and_worker(
        self, session_name: str, *, force: bool = False
    ) -> None:
        worker_path = self.config.worker_script
        if not worker_path.is_file():
            raise FileNotFoundError(f"Worker script not found: {worker_path}")

        worker_hash = _sha256_file(worker_path)
        state = self._read_sync_state(session_name)
        need_dirs = force or state.get("remote_root") != self.config.remote_root
        need_upload = force or need_dirs or state.get("worker_sha256") != worker_hash

        if need_dirs:
            mkdir_code = (
                "import os\n"
                "root = os.environ['COLAB_LTX25_REMOTE_ROOT']\n"
                "for sub in ('', 'inputs', 'jobs', 'outputs'):\n"
                "    os.makedirs(os.path.join(root, sub) if sub else root, exist_ok=True)\n"
                "print('DIRS_OK')\n"
            )
            self._run_colab(
                [
                    "exec",
                    "-s",
                    session_name,
                    "--timeout",
                    "60",
                    "--env",
                    f"COLAB_LTX25_REMOTE_ROOT={self.config.remote_root}",
                ],
                stdin_text=mkdir_code,
                timeout=90,
            )

        if need_upload:
            remote_worker = f"{self.config.remote_root}/worker.py"
            self._run_colab(
                ["upload", "-s", session_name, str(worker_path), remote_worker],
                timeout=120,
            )
            state["remote_root"] = self.config.remote_root
            state["worker_sha256"] = worker_hash
            state["synced_at"] = time.time()
            self._write_sync_state(session_name, state)

    def _execute_worker_action(
        self,
        *,
        session_name: str,
        job: Dict[str, Any],
        wall_timeout: float,
    ) -> Dict[str, Any]:
        job_id = job.get("job_id") or uuid.uuid4().hex[:12]
        remote_job_path = f"{self.config.remote_root}/jobs/job_{job_id}.json"
        remote_result_path = f"{self.config.remote_root}/jobs/result_{job_id}.json"
        job_payload = dict(job)
        job_payload["job_id"] = job_id
        job_payload["result_path"] = remote_result_path

        with tempfile.TemporaryDirectory(prefix="colab_ltx25_job_") as tmpdir:
            local_job = Path(tmpdir) / f"job_{job_id}.json"
            local_job.write_text(
                json.dumps(job_payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            self._run_colab(
                ["upload", "-s", session_name, str(local_job), remote_job_path],
                timeout=60,
                retry_transient=True,
            )

            exec_args = [
                "exec",
                "-s",
                session_name,
                "--timeout",
                str(self.config.exec_idle_timeout),
                "--env",
                f"COLAB_LTX25_REMOTE_ROOT={self.config.remote_root}",
                "--env",
                f"COLAB_LTX25_JOB_PATH={remote_job_path}",
                "--env",
                "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
                "--env",
                "HF_HUB_ENABLE_HF_TRANSFER=1",
            ]
            hf_token = self.config.resolve_hf_token()
            if hf_token:
                exec_args.extend(["--env", f"HF_TOKEN={hf_token}"])
            res = self._run_colab(
                exec_args,
                stdin_text=_REMOTE_DISPATCH_SNIPPET,
                timeout=wall_timeout,
                check=False,
            )

            parsed = _extract_sentinel_json(res.stdout)
            if parsed is None:
                local_res = Path(tmpdir) / f"result_{job_id}.json"
                dl = self._run_colab(
                    ["download", "-s", session_name, remote_result_path, str(local_res)],
                    check=False,
                    timeout=60,
                )
                if dl.returncode == 0 and local_res.is_file():
                    parsed = json.loads(local_res.read_text(encoding="utf-8"))

            if parsed is not None:
                if not parsed.get("ok"):
                    raise ColabBridgeError(
                        f"Remote Colab worker error: {parsed.get('error', 'Unknown error')}",
                        returncode=res.returncode,
                        stdout=res.stdout,
                        stderr=res.stderr,
                        remote_traceback=str(parsed.get("traceback", "")),
                    )
                return parsed

            detail = res.stderr.strip() or res.stdout.strip() or f"exit code {res.returncode}"
            raise ColabBridgeError(
                f"Remote Colab execution did not return structured result: {detail}",
                returncode=res.returncode,
                stdout=res.stdout,
                stderr=res.stderr,
            )

    def generate(
        self,
        *,
        prompt: str,
        ref_image: Optional[str] = None,
        output_dir: Optional[str] = None,
        output_name: Optional[str] = None,
        media_type: str = "video",
        session_name: Optional[str] = None,
        gpu: Optional[str] = None,
        backend: Optional[str] = None,
        params: Optional[Dict[str, Any]] = None,
        reload_model: bool = False,
        auto_start: Optional[bool] = None,
        stop_after: bool = False,
    ) -> Dict[str, Any]:
        """Run end-to-end generation on Colab and download the artifact locally."""
        if not prompt or not prompt.strip():
            raise ValueError("`prompt` must be a non-empty string.")

        media_type_norm = media_type.strip().lower()
        if media_type_norm not in {"video", "image"}:
            raise ValueError("`media_type` must be 'video' or 'image'.")

        ref_path: Optional[Path] = None
        if ref_image:
            ref_path = Path(os.path.expanduser(ref_image)).resolve()
            if not ref_path.is_file():
                raise FileNotFoundError(f"Reference image not found: {ref_path}")

        name = session_name or self.config.session_name
        chosen_gpu = normalize_gpu(gpu) if gpu is not None else self.config.gpu
        chosen_backend = backend or self.config.backend
        allow_auto_start = self.config.auto_start if auto_start is None else auto_start

        out_dir = (
            Path(os.path.expanduser(output_dir)).resolve()
            if output_dir
            else self.config.output_dir
        )
        out_dir.mkdir(parents=True, exist_ok=True)

        ext = ".mp4" if media_type_norm == "video" else ".png"
        job_id = uuid.uuid4().hex[:10]
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        if output_name:
            safe_name = os.path.basename(output_name.strip())
            if safe_name in {"", ".", ".."}:
                raise ValueError(f"Invalid output_name: '{output_name}'")
            if not os.path.splitext(safe_name)[1]:
                safe_name += ext
        else:
            safe_name = f"ltx25_{timestamp}_{_sanitize_slug(prompt, 24)}_{job_id}{ext}"

        local_output = out_dir / safe_name
        remote_output = f"{self.config.remote_root}/outputs/{safe_name}"

        merged_params = dict(self.config.default_params)
        if params:
            merged_params.update(params)
        merged_params["media_type"] = media_type_norm

        t0 = time.time()
        with self._session_lock(name):
            session_recreated = False
            if not self.session_exists(name):
                if not allow_auto_start:
                    raise ColabBridgeError(
                        f"Colab session '{name}' is not active and auto_start is disabled. "
                        "Start it first with `colab_start_session` or `colab-ltx25 start`."
                    )
                self._start_session_unlocked(
                    name=name,
                    gpu=chosen_gpu,
                    tpu=self.config.tpu,
                    high_mem=self.config.high_mem,
                    install_requirements=self.config.auto_install_requirements,
                    warmup=False,
                    backend=chosen_backend,
                    params=merged_params,
                    force_recreate=False,
                )
                session_recreated = True

            remote_result: Optional[Dict[str, Any]] = None
            last_error: Optional[Exception] = None

            for attempt in range(2):
                try:
                    if not session_recreated and attempt == 0:
                        self._ensure_remote_dirs_and_worker(name, force=False)
                    remote_ref: Optional[str] = None
                    if ref_path is not None:
                        ref_ext = ref_path.suffix or ".png"
                        remote_ref = f"{self.config.remote_root}/inputs/ref_{job_id}{ref_ext}"
                        self._run_colab(
                            ["upload", "-s", name, str(ref_path), remote_ref],
                            timeout=120,
                            retry_transient=True,
                        )

                    remote_result = self._execute_worker_action(
                        session_name=name,
                        job={
                            "action": "generate",
                            "job_id": job_id,
                            "backend": chosen_backend,
                            "prompt": prompt,
                            "ref_image_path": remote_ref,
                            "output_path": remote_output,
                            "params": merged_params,
                            "reload_model": reload_model,
                        },
                        wall_timeout=self.config.job_wall_timeout,
                    )
                    break
                except ColabBridgeError as exc:
                    last_error = exc
                    combined_err = f"{exc}\n{exc.stdout}\n{exc.stderr}"
                    is_worker_err = str(exc).startswith("Remote Colab worker error:")
                    if (
                        attempt == 0
                        and allow_auto_start
                        and not is_worker_err
                        and _looks_like_stale_session(combined_err)
                    ):
                        brief_err = str(exc).replace("\n", " ")[:400]
                        print(
                            f"[colab-ltx25] Session '{name}' expired ({brief_err}); recreating VM and retrying...",
                            file=sys.stderr,
                        )
                        self._start_session_unlocked(
                            name=name,
                            gpu=chosen_gpu,
                            tpu=self.config.tpu,
                            high_mem=self.config.high_mem,
                            install_requirements=self.config.auto_install_requirements,
                            warmup=False,
                            backend=chosen_backend,
                            params=merged_params,
                            force_recreate=True,
                        )
                        session_recreated = True
                        continue
                    raise

            if remote_result is None:
                raise last_error or ColabBridgeError("Generation failed unexpectedly.")

            actual_remote_output = str(remote_result.get("output_path") or remote_output)
            self._run_colab(
                ["download", "-s", name, actual_remote_output, str(local_output)],
                timeout=300,
                retry_transient=True,
            )

            if not local_output.is_file() or local_output.stat().st_size == 0:
                raise ColabBridgeError(
                    f"Download completed but local file is missing or empty: {local_output}"
                )

            stopped = False
            if stop_after:
                self._run_colab(["stop", "-s", name], check=False, timeout=60)
                self._clear_sync_state(name)
                stopped = True

        return {
            "ok": True,
            "output_path": str(local_output),
            "media_type": media_type_norm,
            "file_size_bytes": local_output.stat().st_size,
            "session": name,
            "session_created": session_recreated,
            "session_stopped": stopped,
            "backend": chosen_backend,
            "model_cache_hit": bool(remote_result.get("cache_hit", False)),
            "elapsed_seconds": round(time.time() - t0, 3),
            "remote_elapsed_seconds": remote_result.get("elapsed_seconds"),
            "remote_metadata": remote_result.get("metadata", {}),
            "remote_runtime": remote_result.get("runtime", {}),
            "next_step_hint": (
                f"Generated media saved locally at {local_output}. "
                "Call colab_stop_session when finished to stop Google Colab Compute Units billing."
            ),
        }

    def restart_kernel(self, session_name: Optional[str] = None) -> Dict[str, Any]:
        """Reset the remote kernel (clears VRAM / model cache without releasing the VM)."""
        name = session_name or self.config.session_name
        with self._session_lock(name):
            res = self._run_colab(["restart-kernel", "-s", name], timeout=60)
            return {
                "ok": True,
                "session": name,
                "output": (res.stdout + "\n" + res.stderr).strip(),
            }

    def stop_session(
        self,
        *,
        session_name: Optional[str] = None,
        stop_all: bool = False,
    ) -> Dict[str, Any]:
        """Stop the Colab session (or all active sessions) to stop burning compute units."""
        if stop_all:
            res = self._run_colab(["stop", "--all"], timeout=60)
            if self.config.state_dir.is_dir():
                for path in self.config.state_dir.glob("sync_*.json"):
                    path.unlink()
            return {
                "ok": True,
                "stopped_all": True,
                "output": (res.stdout + "\n" + res.stderr).strip(),
            }

        name = session_name or self.config.session_name
        with self._session_lock(name):
            res = self._run_colab(["stop", "-s", name], timeout=60)
            self._clear_sync_state(name)
            return {
                "ok": True,
                "session": name,
                "stopped": True,
                "output": (res.stdout + "\n" + res.stderr).strip(),
            }
