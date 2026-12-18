"""Universal Zero-Dependency Stdio MCP Server for Lightricks LTX-2.5 on Google Colab.

Transport: newline-delimited JSON-RPC 2.0 over stdin/stdout (standard MCP stdio).
All logs/diagnostics go strictly to stderr so stdout remains clean JSON-RPC.
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from typing import Any, Dict, List, Optional, TextIO

from . import __version__
from .client import ColabBridgeClient, ColabBridgeError
from .config import BridgeConfig, load_config

SERVER_NAME = "colab-ltx25-mcp"
DEFAULT_PROTOCOL_VERSION = "2024-11-05"

SERVER_INSTRUCTIONS = (
    "Colab LTX-2.5 Video Studio drives a persistent Google Colab GPU runtime running Lightricks LTX-2.5 "
    "(22B two-stage distilled Text-to-Video & Image-to-Video with synchronized 48kHz audio) and downloads "
    "the resulting MP4 directly to the local filesystem.\n"
    "Recommended workflow:\n"
    "1. Call `colab_doctor` first to verify Google Colab CLI authentication, Compute Units quota, and HF_TOKEN.\n"
    "2. Call `colab_start_session` (default gpu='AUTO' safely falls back A100 -> L4 -> T4 on capacity 503s) "
    "or jump directly to `colab_generate` (which auto-starts the session if inactive).\n"
    "3. For best LTX-2.5 quality, write detailed single-paragraph English visual + camera + lighting + Audio/SFX/dialogue prompts. "
    "Resolutions auto-snap to multiples of 64 (e.g. 1024x576 landscape or 576x1024 vertical 9:16); frame counts auto-snap to 8k+1 "
    "(e.g. 49=2s, 73=3s, 97=4s, 121=5s @ 24fps). On T4 15GB VRAM, keep num_frames <= 73.\n"
    "4. Always call `colab_stop_session` when finished generating so Google Colab Compute Units billing stops immediately."
)

TOOL_DEFINITIONS: List[Dict[str, Any]] = [
    {
        "name": "colab_doctor",
        "description": (
            "Verify bundled/local Google Colab CLI, OAuth/ADC login status, Compute Units balance, "
            "HF_TOKEN readiness, and return actionable setup steps if anything is missing."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "colab_sessions",
        "description": "List all currently active Google Colab sessions on the authenticated account.",
        "inputSchema": {
            "type": "object",
            "properties": {},
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "colab_status",
        "description": (
            "Check target Colab session status and Compute Units balance; optionally probe the remote "
            "GPU model, VRAM, RAM, free disk, and cached models."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_name": {
                    "type": "string",
                    "description": "Optional Colab session name (defaults to configured session_name).",
                },
                "probe_remote": {
                    "type": "boolean",
                    "description": "When true, query the remote kernel GPU hardware and cached models (default false).",
                },
            },
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": True},
    },
    {
        "name": "colab_start_session",
        "description": (
            "Provision or reuse a persistent Colab GPU VM, sync the LTX-2.5 worker, and optionally "
            "pre-download/warmup LTX-2.5 weights. Supports gpu='AUTO' for smart capacity fallback (A100 -> L4 -> T4)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_name": {
                    "type": "string",
                    "description": "Optional custom Colab session name.",
                },
                "gpu": {
                    "type": "string",
                    "enum": ["AUTO", "H100", "A100", "L4", "G4", "T4", "CPU"],
                    "description": "Target GPU accelerator (default AUTO tries A100 -> L4 -> T4 automatically).",
                },
                "high_mem": {
                    "type": "boolean",
                    "description": "Request a High-RAM VM (recommended on Colab Pro/Pro+ for 22B LTX-2.5).",
                },
                "install_requirements": {
                    "type": "boolean",
                    "description": "Install remote_requirements.txt explicitly before inference.",
                },
                "warmup": {
                    "type": "boolean",
                    "description": "Immediately clone Lightricks/LTX-2, download ~66GB split weights, and cache pipeline in memory.",
                },
                "backend": {
                    "type": "string",
                    "enum": ["ltx25", "demo", "custom"],
                    "description": "Remote backend: 'ltx25' (default Lightricks LTX-2.5), 'demo' (0-weight smoke test), or 'custom'.",
                },
                "offload_mode": {
                    "type": "string",
                    "enum": ["auto", "none", "cpu", "disk"],
                    "description": "Weight offload strategy (default auto: none on 80GB, cpu on 40/24/16GB high-RAM, disk on low-RAM).",
                },
                "quantization": {
                    "type": "string",
                    "enum": ["auto", "none", "fp8-cast", "fp8-scaled-mm"],
                    "description": "Quantization policy (default auto: BF16 on 80GB, fp8-cast on <=40GB).",
                },
                "video_vae": {
                    "type": "string",
                    "enum": ["auto", "conv", "diffusion"],
                    "description": "Video VAE variant: 'conv' (default, fast & low-VRAM) or 'diffusion' (DiffVAE).",
                },
                "model_dir": {
                    "type": "string",
                    "description": "Remote directory on Colab VM (or mounted Google Drive) for LTX-2.5 checkpoints.",
                },
                "force_recreate": {
                    "type": "boolean",
                    "description": "Destroy any existing session with the same name and provision a fresh VM.",
                },
                "params": {
                    "type": "object",
                    "description": "Optional extra worker parameters forwarded to warmup.",
                },
            },
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False},
    },
    {
        "name": "colab_generate",
        "description": (
            "Generate a synchronized 48kHz audio-video MP4 on Google Colab with Lightricks LTX-2.5 "
            "(Text-to-Video or Image-to-Video via local `ref_image`) and download it locally. "
            "Returns local absolute `output_path`, duration, seed, and GPU metadata."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Detailed visual, camera, lighting, and Audio/SFX/dialogue prompt (English recommended for LTX-2.5).",
                },
                "ref_image": {
                    "type": "string",
                    "description": "Optional absolute local path to a first-frame reference image for Image-to-Video (I2V).",
                },
                "media_type": {
                    "type": "string",
                    "enum": ["video", "image"],
                    "description": "Output media type: 'video' (default .mp4 for LTX-2.5) or 'image' (demo/custom backends).",
                },
                "output_dir": {
                    "type": "string",
                    "description": "Optional local directory path to save the downloaded MP4.",
                },
                "output_name": {
                    "type": "string",
                    "description": "Optional output filename (extension auto-appended if omitted).",
                },
                "session_name": {
                    "type": "string",
                    "description": "Optional Colab session name.",
                },
                "gpu": {
                    "type": "string",
                    "enum": ["AUTO", "H100", "A100", "L4", "G4", "T4", "CPU"],
                    "description": "GPU type to request if auto-starting a new session (default AUTO).",
                },
                "backend": {
                    "type": "string",
                    "enum": ["ltx25", "demo", "custom"],
                    "description": "Inference backend override ('ltx25', 'demo', or 'custom').",
                },
                "width": {
                    "type": "integer",
                    "minimum": 128,
                    "description": "Output width in pixels (snapped to multiple of 64; e.g. 1024 for 16:9 or 576 for 9:16).",
                },
                "height": {
                    "type": "integer",
                    "minimum": 128,
                    "description": "Output height in pixels (snapped to multiple of 64; e.g. 576 for 16:9 or 1024 for 9:16).",
                },
                "duration": {
                    "type": "number",
                    "minimum": 0.5,
                    "description": "Target duration in seconds (default 5.0s; ignored when num_frames is provided).",
                },
                "num_frames": {
                    "type": "integer",
                    "minimum": 9,
                    "description": "Exact frame count (auto-snapped to 8k+1: 49=2s, 73=3s, 97=4s, 121=5s @ 24fps).",
                },
                "fps": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Frames per second (default 24).",
                },
                "steps": {
                    "type": "integer",
                    "minimum": 1,
                    "description": "Optional steps (custom backends only; LTX-2.5 distilled uses fixed optimal 8+4 steps).",
                },
                "seed": {
                    "type": "integer",
                    "description": "Deterministic random seed.",
                },
                "image_strength": {
                    "type": "number",
                    "minimum": 0.0,
                    "maximum": 1.0,
                    "description": "First-frame conditioning strength for I2V (0.0–1.0, default 1.0).",
                },
                "enhance_prompt": {
                    "type": "boolean",
                    "description": "Enable LTX-2.5 built-in Gemma prompt enhancer (default false).",
                },
                "offload_mode": {
                    "type": "string",
                    "enum": ["auto", "none", "cpu", "disk"],
                    "description": "LTX-2.5 memory offload strategy.",
                },
                "quantization": {
                    "type": "string",
                    "enum": ["auto", "none", "fp8-cast", "fp8-scaled-mm"],
                    "description": "LTX-2.5 weight quantization mode.",
                },
                "video_vae": {
                    "type": "string",
                    "enum": ["auto", "conv", "diffusion"],
                    "description": "LTX-2.5 video VAE variant.",
                },
                "negative_prompt": {
                    "type": "string",
                    "description": "Optional negative prompt.",
                },
                "model_id": {
                    "type": "string",
                    "description": "Hugging Face repo ID (default Lightricks/LTX-2.5).",
                },
                "model_dir": {
                    "type": "string",
                    "description": "Colab VM path (or mounted Google Drive path) for LTX-2.5 weights.",
                },
                "extra_params": {
                    "type": "object",
                    "description": "Optional extra worker parameters dictionary.",
                },
                "reload_model": {
                    "type": "boolean",
                    "description": "Force reloading model weights in the remote kernel.",
                },
                "stop_after": {
                    "type": "boolean",
                    "description": "Immediately stop the Colab VM after downloading the MP4 to stop billing (default false).",
                },
            },
            "required": ["prompt"],
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False},
    },
    {
        "name": "colab_restart_kernel",
        "description": "Restart the remote Colab IPython kernel to clear GPU VRAM without terminating the VM or losing downloaded weights.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_name": {
                    "type": "string",
                    "description": "Optional Colab session name.",
                }
            },
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False},
    },
    {
        "name": "colab_stop_session",
        "description": "Terminate one or all active Google Colab GPU sessions immediately to stop Compute Units billing.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "session_name": {
                    "type": "string",
                    "description": "Optional Colab session name to stop.",
                },
                "stop_all": {
                    "type": "boolean",
                    "description": "When true, terminate every active Colab session on this account.",
                },
            },
            "additionalProperties": False,
        },
        "annotations": {"readOnlyHint": False, "destructiveHint": True},
    },
]


class ColabMcpServer:
    """Handles MCP JSON-RPC 2.0 requests backed by ColabBridgeClient."""

    def __init__(self, client: ColabBridgeClient) -> None:
        self.client = client

    def _call_tool(self, name: str, arguments: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(arguments, dict):
            return self._tool_error("Tool arguments must be a JSON object.")

        try:
            if name == "colab_doctor":
                res = self.client.doctor()
                return self._tool_ok(res, is_error=not res.get("ok", False))

            if name == "colab_sessions":
                return self._tool_ok(self.client.list_sessions())

            if name == "colab_status":
                res = self.client.status(
                    session_name=arguments.get("session_name"),
                    probe_remote=bool(arguments.get("probe_remote", False)),
                )
                return self._tool_ok(res)

            if name == "colab_start_session":
                start_params: Dict[str, Any] = dict(arguments.get("params") or {})
                for key in ("offload_mode", "quantization", "video_vae", "model_dir"):
                    if key in arguments and arguments[key] is not None:
                        start_params[key] = arguments[key]
                res = self.client.start_session(
                    session_name=arguments.get("session_name"),
                    gpu=arguments.get("gpu"),
                    high_mem=arguments.get("high_mem"),
                    install_requirements=arguments.get("install_requirements"),
                    warmup=bool(arguments.get("warmup", False)),
                    backend=arguments.get("backend"),
                    params=start_params,
                    force_recreate=bool(arguments.get("force_recreate", False)),
                )
                return self._tool_ok(res)

            if name == "colab_generate":
                prompt = arguments.get("prompt")
                if not isinstance(prompt, str) or not prompt.strip():
                    return self._tool_error("Missing required non-empty string parameter: prompt")

                params: Dict[str, Any] = {}
                extra = arguments.get("extra_params")
                if isinstance(extra, dict):
                    params.update(extra)
                for key in (
                    "width",
                    "height",
                    "duration",
                    "num_frames",
                    "fps",
                    "steps",
                    "seed",
                    "image_strength",
                    "enhance_prompt",
                    "offload_mode",
                    "quantization",
                    "video_vae",
                    "negative_prompt",
                    "model_id",
                    "model_dir",
                ):
                    if key in arguments and arguments[key] is not None:
                        params[key] = arguments[key]

                res = self.client.generate(
                    prompt=prompt,
                    ref_image=arguments.get("ref_image"),
                    output_dir=arguments.get("output_dir"),
                    output_name=arguments.get("output_name"),
                    media_type=str(arguments.get("media_type") or "video"),
                    session_name=arguments.get("session_name"),
                    gpu=arguments.get("gpu"),
                    backend=arguments.get("backend"),
                    params=params,
                    reload_model=bool(arguments.get("reload_model", False)),
                    stop_after=bool(arguments.get("stop_after", False)),
                )
                return self._tool_ok(res)

            if name == "colab_restart_kernel":
                res = self.client.restart_kernel(session_name=arguments.get("session_name"))
                return self._tool_ok(res)

            if name == "colab_stop_session":
                res = self.client.stop_session(
                    session_name=arguments.get("session_name"),
                    stop_all=bool(arguments.get("stop_all", False)),
                )
                return self._tool_ok(res)

            return self._tool_error(f"Unknown tool: {name}")

        except ColabBridgeError as exc:
            payload: Dict[str, Any] = {"ok": False, "error": str(exc)}
            if exc.returncode is not None:
                payload["returncode"] = exc.returncode
            if exc.remote_traceback:
                payload["remote_traceback"] = exc.remote_traceback
            return self._tool_ok(payload, is_error=True)
        except Exception as exc:
            return self._tool_error(str(exc))

    @staticmethod
    def _tool_ok(payload: Dict[str, Any], *, is_error: bool = False) -> Dict[str, Any]:
        result: Dict[str, Any] = {
            "content": [
                {
                    "type": "text",
                    "text": json.dumps(payload, ensure_ascii=False, indent=2),
                }
            ]
        }
        if is_error:
            result["isError"] = True
        return result

    @staticmethod
    def _tool_error(message: str) -> Dict[str, Any]:
        return {
            "isError": True,
            "content": [
                {
                    "type": "text",
                    "text": json.dumps({"ok": False, "error": message}, ensure_ascii=False),
                }
            ],
        }

    def handle_message(self, message: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Process one JSON-RPC 2.0 request. Returns None for notifications."""
        method = message.get("method")
        req_id = message.get("id")

        if method is None:
            return None
        if "id" not in message:
            return None

        params = message.get("params")
        if params is None:
            params = {}

        try:
            if method == "initialize":
                proto = (
                    params.get("protocolVersion")
                    if isinstance(params, dict) and params.get("protocolVersion")
                    else DEFAULT_PROTOCOL_VERSION
                )
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {
                        "protocolVersion": proto,
                        "serverInfo": {"name": SERVER_NAME, "version": __version__},
                        "capabilities": {"tools": {}},
                        "instructions": SERVER_INSTRUCTIONS,
                    },
                }

            if method == "ping":
                return {"jsonrpc": "2.0", "id": req_id, "result": {}}

            if method == "tools/list":
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"tools": TOOL_DEFINITIONS},
                }

            if method == "tools/call":
                if not isinstance(params, dict) or not isinstance(params.get("name"), str):
                    return {
                        "jsonrpc": "2.0",
                        "id": req_id,
                        "error": {"code": -32602, "message": "Invalid tools/call params."},
                    }
                tool_result = self._call_tool(
                    params["name"], params.get("arguments") or {}
                )
                return {"jsonrpc": "2.0", "id": req_id, "result": tool_result}

            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            }
        except Exception as exc:
            print(f"[{SERVER_NAME}] Unhandled error:\n{traceback.format_exc()}", file=sys.stderr)
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32603, "message": str(exc)},
            }

    def serve_stdio(self, stdin: TextIO = sys.stdin, stdout: TextIO = sys.stdout) -> None:
        for raw_line in stdin:
            line = raw_line.strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError:
                self._write(
                    stdout,
                    {
                        "jsonrpc": "2.0",
                        "id": None,
                        "error": {"code": -32700, "message": "Invalid JSON."},
                    },
                )
                continue

            if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0":
                self._write(
                    stdout,
                    {
                        "jsonrpc": "2.0",
                        "id": msg.get("id") if isinstance(msg, dict) else None,
                        "error": {"code": -32600, "message": "Invalid JSON-RPC request."},
                    },
                )
                continue

            resp = self.handle_message(msg)
            if resp is not None:
                self._write(stdout, resp)

    @staticmethod
    def _write(stdout: TextIO, payload: Dict[str, Any]) -> None:
        stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
        stdout.flush()


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Universal Colab LTX-2.5 Stdio MCP Server")
    parser.add_argument("--config", default=None, help="Optional path to JSON config file.")
    args = parser.parse_args(argv)

    cfg: BridgeConfig = load_config(args.config)
    client = ColabBridgeClient(cfg)
    server = ColabMcpServer(client)
    server.serve_stdio()
    return 0


if __name__ == "__main__":
    sys.exit(main())
