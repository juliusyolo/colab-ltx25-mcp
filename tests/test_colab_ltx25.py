"""Unit and integration tests for universal colab_ltx25 package (config, client, worker, CLI, MCP)."""

from __future__ import annotations

import builtins
import contextlib
import io
import json
import os
import stat
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path
from typing import Any, Dict, List

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from colab_ltx25 import cli, remote_worker
from colab_ltx25.client import ColabBridgeClient, _redact_args
from colab_ltx25.config import (
    BridgeConfig,
    _clean_env_val,
    discover_hf_token,
    load_config,
    normalize_gpu,
    parse_gpu_ladder,
)
from colab_ltx25.mcp_server import ColabMcpServer

# A fake `colab` executable simulating persistent Colab VMs & 503 capacity fallback on temp disk.
_FAKE_COLAB_SCRIPT = r"""#!/usr/bin/env python3
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

STATE_ROOT = Path(os.environ["FAKE_COLAB_STATE"])
STATE_ROOT.mkdir(parents=True, exist_ok=True)
SESSIONS_FILE = STATE_ROOT / "sessions.json"
FAIL_ONCE_FILE = STATE_ROOT / "fail_next_exec"
FAIL_503_GPUS_FILE = STATE_ROOT / "fail_503_gpus.json"

def load_sessions():
    if SESSIONS_FILE.is_file():
        return json.loads(SESSIONS_FILE.read_text(encoding="utf-8"))
    return {}

def save_sessions(data):
    SESSIONS_FILE.write_text(json.dumps(data), encoding="utf-8")

def map_remote(session, remote_path):
    return STATE_ROOT / "vms" / session / remote_path.lstrip("/")

args = sys.argv[1:]
while args and args[0].startswith("--"):
    opt = args.pop(0)
    if opt in ("--auth", "--config") and args:
        args.pop(0)

if not args:
    sys.exit(2)

cmd = args.pop(0)

if cmd == "version":
    print("Version: 0.8.1-fake")
    sys.exit(0)

if cmd == "usage":
    print("Current balance: 999.00 compute units\nUsage rate: 0.00/hr\nActive assignments: 0")
    sys.exit(0)

if cmd == "sessions":
    sessions = load_sessions()
    if not sessions:
        print("[colab] No active sessions found on server.")
    else:
        for name, meta in sessions.items():
            print(f"[{name}] Hardware: {meta.get('gpu', 'CPU')}")
    sys.exit(0)

if cmd == "new":
    name = "default"
    gpu = "CPU"
    i = 0
    while i < len(args):
        if args[i] in ("-s", "--session"):
            name = args[i + 1]
            i += 2
        elif args[i] == "--gpu":
            gpu = args[i + 1]
            i += 2
        else:
            i += 1
    if FAIL_503_GPUS_FILE.is_file():
        blocked = json.loads(FAIL_503_GPUS_FILE.read_text(encoding="utf-8"))
        if gpu in blocked:
            print(f"[colab] Backend returned HTTP 503 while allocating {gpu}.", file=sys.stderr)
            sys.exit(1)
    sessions = load_sessions()
    sessions[name] = {"gpu": gpu}
    save_sessions(sessions)
    (STATE_ROOT / "vms" / name / "content").mkdir(parents=True, exist_ok=True)
    print(f"Created session {name} ({gpu})")
    sys.exit(0)

if cmd == "status":
    name = "default"
    for i, tok in enumerate(args):
        if tok in ("-s", "--session") and i + 1 < len(args):
            name = args[i + 1]
    sessions = load_sessions()
    if name not in sessions:
        print(f"Session not found: {name}", file=sys.stderr)
        sys.exit(1)
    print(f"[{name}] Hardware: {sessions[name]['gpu']} Status: IDLE")
    sys.exit(0)

if cmd == "stop":
    sessions = load_sessions()
    if "--all" in args:
        sessions.clear()
        save_sessions(sessions)
        print("Stopped all sessions")
        sys.exit(0)
    name = "default"
    for i, tok in enumerate(args):
        if tok in ("-s", "--session") and i + 1 < len(args):
            name = args[i + 1]
    sessions.pop(name, None)
    save_sessions(sessions)
    print(f"Stopped {name}")
    sys.exit(0)

if cmd == "restart-kernel":
    print("Kernel restarted")
    sys.exit(0)

if cmd == "upload":
    name = "default"
    pos = []
    i = 0
    while i < len(args):
        if args[i] in ("-s", "--session"):
            name = args[i + 1]
            i += 2
        else:
            pos.append(args[i])
            i += 1
    sessions = load_sessions()
    if name not in sessions:
        print(f"Session not found: {name}", file=sys.stderr)
        sys.exit(1)
    dst = map_remote(name, pos[1])
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(Path(pos[0]), dst)
    print(f"Uploaded {pos[0]} -> {pos[1]}")
    sys.exit(0)

if cmd == "download":
    name = "default"
    pos = []
    i = 0
    while i < len(args):
        if args[i] in ("-s", "--session"):
            name = args[i + 1]
            i += 2
        else:
            pos.append(args[i])
            i += 1
    sessions = load_sessions()
    if name not in sessions:
        print(f"Session not found: {name}", file=sys.stderr)
        sys.exit(1)
    src = map_remote(name, pos[0])
    if not src.is_file():
        print(f"Remote file not found: {pos[0]}", file=sys.stderr)
        sys.exit(1)
    dst = Path(pos[1])
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    print(f"Downloaded {pos[0]} -> {dst}")
    sys.exit(0)

if cmd == "exec":
    name = "default"
    env_pairs = {}
    i = 0
    while i < len(args):
        if args[i] in ("-s", "--session"):
            name = args[i + 1]
            i += 2
        elif args[i] == "--env":
            k, v = args[i + 1].split("=", 1)
            env_pairs[k] = v
            i += 2
        elif args[i] in ("--timeout", "-f", "--file"):
            i += 2
        else:
            i += 1
    sessions = load_sessions()
    if name not in sessions:
        print(f"Session not found: {name}", file=sys.stderr)
        sys.exit(1)
    if FAIL_ONCE_FILE.is_file():
        FAIL_ONCE_FILE.unlink()
        sessions.pop(name, None)
        save_sessions(sessions)
        print("WebSocketConnectionClosedException: Connection is already closed.", file=sys.stderr)
        sys.exit(1)

    code = sys.stdin.read()
    vm_root = STATE_ROOT / "vms" / name
    env = dict(os.environ)
    for k, v in env_pairs.items():
        if v.startswith("/content"):
            env[k] = str(vm_root / v.lstrip("/"))
        else:
            env[k] = v
    job_key = "COLAB_LTX25_JOB_PATH"
    if job_key in env and os.path.isfile(env[job_key]):
        jp = Path(env[job_key])
        job = json.loads(jp.read_text(encoding="utf-8"))
        for field in ("output_path", "result_path", "ref_image_path"):
            val = job.get(field)
            if isinstance(val, str) and val.startswith("/content"):
                job[field] = str(vm_root / val.lstrip("/"))
        jp.write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")

    proc = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    out = proc.stdout.replace(str(vm_root) + "/", "/")
    sys.stdout.write(out)
    sys.stderr.write(proc.stderr)
    sys.exit(proc.returncode)

print(f"Unknown fake colab cmd: {cmd}", file=sys.stderr)
sys.exit(2)
"""


class ConfigTests(unittest.TestCase):
    def test_normalize_gpu_and_ladder(self) -> None:
        self.assertEqual(normalize_gpu("auto"), "AUTO")
        self.assertEqual(normalize_gpu("l4"), "L4")
        self.assertEqual(normalize_gpu("A100"), "A100")
        self.assertIsNone(normalize_gpu("cpu"))
        self.assertIsNone(normalize_gpu(""))
        with self.assertRaises(ValueError):
            normalize_gpu("RTX4090")

        ladder = parse_gpu_ladder("H100,A100:hm,L4,T4:true")
        self.assertEqual(ladder, (("H100", False), ("A100", True), ("L4", False), ("T4", True)))

    def test_clean_env_ignores_empty_and_unresolved_templates(self) -> None:
        self.assertIsNone(_clean_env_val(""))
        self.assertIsNone(_clean_env_val("   "))
        self.assertIsNone(_clean_env_val("{{secret.hfToken}}"))
        self.assertEqual(_clean_env_val("  A100  "), "A100")

    def test_env_overrides_handle_empty_templates(self) -> None:
        saved = {k: os.environ.get(k) for k in ("COLAB_GPU", "COLAB_HIGH_MEM", "HF_TOKEN", "COLAB_SESSION")}
        try:
            os.environ["COLAB_GPU"] = "{{config.defaultGpu}}"
            os.environ["COLAB_HIGH_MEM"] = ""
            os.environ["HF_TOKEN"] = "{{secret.hfToken}}"
            os.environ["COLAB_SESSION"] = "custom-sess"
            cfg = load_config()
            self.assertEqual(cfg.gpu, "AUTO")
            self.assertTrue(cfg.high_mem)
            self.assertEqual(cfg.session_name, "custom-sess")
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v


class RemoteWorkerTests(unittest.TestCase):
    def setUp(self) -> None:
        if hasattr(builtins, "__colab_ltx25_cache__"):
            delattr(builtins, "__colab_ltx25_cache__")

    def test_ltx25_helpers_and_profiles(self) -> None:
        self.assertEqual(remote_worker.snap_ltx25_resolution(1024, 576), (1024, 576))
        self.assertEqual(remote_worker.snap_ltx25_resolution(576, 1024), (576, 1024))
        self.assertEqual(remote_worker.snap_ltx25_resolution(1280, 720), (1280, 704))
        self.assertEqual(remote_worker.resolve_ltx25_num_frames(None, 5.0, 24.0), 121)
        self.assertEqual(remote_worker.resolve_ltx25_num_frames(75, None, 24.0), 73)

        h100 = remote_worker.select_ltx25_memory_profile(80.0, 160.0, gpu_name="NVIDIA H100")
        self.assertEqual((h100["offload_mode"], h100["quantization"]), ("none", "none"))
        l4 = remote_worker.select_ltx25_memory_profile(22.0, 53.0, gpu_name="NVIDIA L4")
        self.assertEqual((l4["offload_mode"], l4["quantization"]), ("cpu", "fp8-cast"))
        low_ram = remote_worker.select_ltx25_memory_profile(15.0, 16.0, gpu_name="Tesla T4")
        self.assertEqual((low_ram["offload_mode"], low_ram["quantization"]), ("disk", "fp8-cast"))

    def test_hf_token_redaction(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tok_file = Path(tmp) / "hf_tok"
            tok_file.write_text("hf_test_secret_abc\n", encoding="utf-8")
            prev = os.environ.pop("HF_TOKEN", None)
            prev2 = os.environ.pop("HUGGING_FACE_HUB_TOKEN", None)
            try:
                self.assertEqual(discover_hf_token(tok_file), "hf_test_secret_abc")
            finally:
                if prev is not None:
                    os.environ["HF_TOKEN"] = prev
                if prev2 is not None:
                    os.environ["HUGGING_FACE_HUB_TOKEN"] = prev2
        redacted = _redact_args(["exec", "--env", "HF_TOKEN=hf_abc123", "--env", "FOO=bar"])
        self.assertNotIn("hf_abc123", redacted)
        self.assertIn("HF_TOKEN=<REDACTED>", redacted)

    def test_ltx25_mocked_pipeline_i2v(self) -> None:
        calls: List[Dict[str, Any]] = []

        class _FakePipeline:
            def stream_chunks(self, **kwargs: Any) -> Any:
                calls.append(kwargs)
                return iter(["c0"]), kwargs["num_frames"], None

        fake_torch = types.ModuleType("torch")
        fake_torch.inference_mode = contextlib.nullcontext  # type: ignore[attr-defined]
        fake_video_vae = types.ModuleType("ltx_core.model.video_vae")
        fake_video_vae.AUTO_TILING = "AUTO"  # type: ignore[attr-defined]
        fake_media_io = types.ModuleType("ltx_pipelines.utils.media_io")

        def _fake_encode(chunks: Any, *, fps: float, output_path: str, video_chunks_number: Any) -> None:
            list(chunks)
            Path(output_path).write_bytes(b"\x00\x00\x00\x18ftypmp42ltx25")

        fake_media_io.encode_media_segments = _fake_encode  # type: ignore[attr-defined]
        fake_types = types.ModuleType("ltx_pipelines.utils.types")

        class _FakeImgCond:
            @classmethod
            def at(cls, path: str, frame_idx: int, strength: float) -> Dict[str, Any]:
                return {"path": path, "frame_idx": frame_idx, "strength": strength}

        fake_types.ImageConditioningInput = _FakeImgCond  # type: ignore[attr-defined]
        injected = {
            "torch": fake_torch,
            "ltx_core": types.ModuleType("ltx_core"),
            "ltx_core.model": types.ModuleType("ltx_core.model"),
            "ltx_core.model.video_vae": fake_video_vae,
            "ltx_pipelines": types.ModuleType("ltx_pipelines"),
            "ltx_pipelines.utils": types.ModuleType("ltx_pipelines.utils"),
            "ltx_pipelines.utils.media_io": fake_media_io,
            "ltx_pipelines.utils.types": fake_types,
        }
        saved = {k: sys.modules.get(k) for k in injected}
        sys.modules.update(injected)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                ref = Path(tmp) / "ref.png"
                ref.write_bytes(b"png")
                out = str(Path(tmp) / "out.mp4")
                bundle = {
                    "kind": "ltx25",
                    "repo_id": "Lightricks/LTX-2.5",
                    "profile": {"offload_mode": "cpu", "quantization": "fp8-cast", "video_vae": "conv"},
                    "pipeline": _FakePipeline(),
                }
                meta = remote_worker._run_ltx25_inference(
                    bundle,
                    prompt="Rain on neon pavement",
                    ref_image_path=str(ref),
                    output_path=out,
                    params={"width": 576, "height": 1024, "num_frames": 73, "fps": 24, "seed": 7},
                )
                self.assertTrue(Path(out).is_file())
                self.assertEqual(meta["mode"], "i2v")
                self.assertEqual(meta["num_frames"], 73)
                self.assertEqual(calls[0]["images"][0]["strength"], 1.0)
        finally:
            for k, old in saved.items():
                if old is None:
                    sys.modules.pop(k, None)
                else:
                    sys.modules[k] = old


class IntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self._tmp.name)
        self.fake_colab = self.tmp_path / "fake_colab"
        self.fake_colab.write_text(_FAKE_COLAB_SCRIPT, encoding="utf-8")
        self.fake_colab.chmod(self.fake_colab.stat().st_mode | stat.S_IXUSR)
        self.fake_state = self.tmp_path / "fake_state"
        self.fake_state.mkdir(parents=True, exist_ok=True)
        self._prev_env = os.environ.get("FAKE_COLAB_STATE")
        os.environ["FAKE_COLAB_STATE"] = str(self.fake_state)

        self.cfg = BridgeConfig(
            colab_bin=str(self.fake_colab),
            session_name="colab-ltx25-test",
            gpu="AUTO",
            output_dir=self.tmp_path / "outputs",
            state_dir=self.tmp_path / ".state",
            backend="demo",
        ).validate()
        self.client = ColabBridgeClient(self.cfg)

    def tearDown(self) -> None:
        if self._prev_env is None:
            os.environ.pop("FAKE_COLAB_STATE", None)
        else:
            os.environ["FAKE_COLAB_STATE"] = self._prev_env
        self._tmp.cleanup()

    def test_auto_gpu_503_fallback_and_websocket_recovery(self) -> None:
        # Simulate A100 returning HTTP 503 -> AUTO must transparently fall back to L4
        (self.fake_state / "fail_503_gpus.json").write_text(json.dumps(["A100"]), encoding="utf-8")
        started = self.client.start_session(gpu="AUTO")
        self.assertTrue(started["ok"])
        self.assertEqual(started["gpu"], "L4")
        self.assertGreaterEqual(len(started["allocation_attempts"]), 3)

        # Generate image cleanly on L4
        res1 = self.client.generate(prompt="Test shot 1", media_type="image", params={"width": 256, "height": 144})
        self.assertTrue(res1["ok"])
        self.assertTrue(Path(res1["output_path"]).is_file())

        # Simulate dropped WebSocket on next exec -> auto-recreates session and succeeds
        (self.fake_state / "fail_next_exec").write_text("1", encoding="utf-8")
        res2 = self.client.generate(prompt="Test shot 2", media_type="image", params={"width": 256, "height": 144})
        self.assertTrue(res2["ok"])
        self.assertTrue(res2["session_created"])

        stopped = self.client.stop_session(stop_all=True)
        self.assertTrue(stopped["ok"])

    def test_mcp_stdio_all_7_tools(self) -> None:
        server = ColabMcpServer(self.client)
        reqs = [
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": "2025-03-26"}}),
            json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}),
            json.dumps({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "colab_doctor", "arguments": {}}}),
            json.dumps({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "colab_sessions", "arguments": {}}}),
            json.dumps({"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "colab_generate", "arguments": {"prompt": "MCP universal test", "media_type": "image", "width": 256, "height": 144}}}),
            json.dumps({"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "colab_stop_session", "arguments": {"stop_all": True}}}),
        ]
        out = io.StringIO()
        server.serve_stdio(stdin=io.StringIO("\n".join(reqs) + "\n"), stdout=out)
        lines = [json.loads(ln) for ln in out.getvalue().splitlines() if ln.strip()]
        self.assertEqual(len(lines), 6)

        tools = [t["name"] for t in lines[1]["result"]["tools"]]
        self.assertEqual(
            tools,
            [
                "colab_doctor",
                "colab_sessions",
                "colab_status",
                "colab_start_session",
                "colab_generate",
                "colab_restart_kernel",
                "colab_stop_session",
            ],
        )
        doc_body = json.loads(lines[2]["result"]["content"][0]["text"])
        self.assertTrue(doc_body["ok"])
        gen_body = json.loads(lines[4]["result"]["content"][0]["text"])
        self.assertTrue(gen_body["ok"])
        self.assertTrue(Path(gen_body["output_path"]).is_file())


if __name__ == "__main__":
    unittest.main()
