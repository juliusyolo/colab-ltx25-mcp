"""Universal CLI entrypoint (`colab-ltx25`) for driving Lightricks LTX-2.5 on Google Colab."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from typing import Any, Dict, List, Optional

from . import __version__
from .client import ColabBridgeClient, ColabBridgeError
from .config import load_config


def _print_json(payload: Dict[str, Any], *, compact: bool = False) -> None:
    if compact:
        print(json.dumps(payload, ensure_ascii=False))
    else:
        print(json.dumps(payload, ensure_ascii=False, indent=2))


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="colab-ltx25",
        description="Universal CLI for generating synchronized 48kHz audio-video MP4s on Google Colab with Lightricks LTX-2.5.",
    )
    parser.add_argument("--version", action="version", version=f"colab-ltx25 {__version__}")
    parser.add_argument(
        "--config",
        default=None,
        help="Path to JSON config file (defaults to ~/.colab-ltx25/config.json if present).",
    )
    parser.add_argument("--compact", action="store_true", help="Print compact single-line JSON.")

    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("doctor", help="Check colab CLI, OAuth/ADC login, quota, and HF_TOKEN readiness.")
    sub.add_parser("login", help="Run interactive Google Colab OAuth browser login in this terminal.")
    sub.add_parser("sessions", help="List all active Colab sessions.")

    p_status = sub.add_parser("status", help="Show status for the target Colab session.")
    p_status.add_argument("-s", "--session", default=None, help="Colab session name.")
    p_status.add_argument("--probe", action="store_true", help="Probe remote GPU and cached models.")
    p_status.add_argument("--no-usage", action="store_true", help="Skip querying compute unit balance.")

    p_start = sub.add_parser("start", help="Start or reuse a persistent Colab GPU session.")
    p_start.add_argument("-s", "--session", default=None, help="Colab session name.")
    p_start.add_argument(
        "--gpu",
        default=None,
        help="GPU type: AUTO (smart fallback A100->L4->T4), H100, A100, L4, G4, T4, or CPU.",
    )
    p_start.add_argument("--tpu", default=None, help="TPU type: V5E1, V6E1.")
    p_start.add_argument("--high-mem", action="store_true", default=None, help="Request High-RAM VM.")
    p_start.add_argument("--install-requirements", action="store_true", default=None)
    p_start.add_argument("--warmup", action="store_true", help="Pre-load LTX-2.5 weights immediately.")
    p_start.add_argument("--backend", default=None, choices=["ltx25", "demo", "custom"])
    p_start.add_argument("--offload-mode", default=None, choices=["auto", "none", "cpu", "disk"])
    p_start.add_argument(
        "--quantization", default=None, choices=["auto", "none", "fp8-cast", "fp8-scaled-mm"]
    )
    p_start.add_argument("--video-vae", default=None, choices=["auto", "conv", "diffusion"])
    p_start.add_argument("--model-dir", default=None, help="Remote directory on Colab VM for weights.")
    p_start.add_argument("--recreate", action="store_true", help="Destroy existing session and recreate.")
    p_start.add_argument("--extra-json", default=None, help="Extra JSON dict of worker params.")

    p_gen = sub.add_parser("generate", aliases=["gen"], help="Generate video on Colab and download locally.")
    p_gen.add_argument("-p", "--prompt", required=True, help="Generation prompt.")
    p_gen.add_argument("-r", "--ref-image", default=None, help="Optional local reference image (I2V).")
    p_gen.add_argument("-o", "--output-dir", default=None, help="Local output directory.")
    p_gen.add_argument("--output-name", default=None, help="Optional output filename.")
    p_gen.add_argument("--media-type", default="video", choices=["video", "image"])
    p_gen.add_argument("-s", "--session", default=None, help="Colab session name.")
    p_gen.add_argument("--gpu", default=None, help="GPU type if auto-starting (AUTO/H100/A100/L4/G4/T4/CPU).")
    p_gen.add_argument("--backend", default=None, choices=["ltx25", "demo", "custom"])
    p_gen.add_argument("--model-id", default=None)
    p_gen.add_argument("--model-dir", default=None)
    p_gen.add_argument("--negative-prompt", default=None)
    p_gen.add_argument("--width", type=int, default=None)
    p_gen.add_argument("--height", type=int, default=None)
    p_gen.add_argument("--duration", type=float, default=None)
    p_gen.add_argument("--num-frames", type=int, default=None)
    p_gen.add_argument("--fps", type=int, default=None)
    p_gen.add_argument("--steps", type=int, default=None)
    p_gen.add_argument("--seed", type=int, default=None)
    p_gen.add_argument("--image-strength", type=float, default=None)
    p_gen.add_argument("--enhance-prompt", action="store_true", default=None)
    p_gen.add_argument("--offload-mode", default=None, choices=["auto", "none", "cpu", "disk"])
    p_gen.add_argument(
        "--quantization", default=None, choices=["auto", "none", "fp8-cast", "fp8-scaled-mm"]
    )
    p_gen.add_argument("--video-vae", default=None, choices=["auto", "conv", "diffusion"])
    p_gen.add_argument("--extra-json", default=None)
    p_gen.add_argument("--reload-model", action="store_true")
    p_gen.add_argument("--no-auto-start", action="store_true")
    p_gen.add_argument("--stop-after", action="store_true")

    p_inst = sub.add_parser("install", help="Install pip packages on the active Colab VM.")
    p_inst.add_argument("-s", "--session", default=None)
    p_inst.add_argument("-r", "--requirement", default=None)
    p_inst.add_argument("packages", nargs="*")

    p_restart = sub.add_parser("restart", help="Restart the remote Colab kernel (clears VRAM).")
    p_restart.add_argument("-s", "--session", default=None)

    p_stop = sub.add_parser("stop", help="Stop one or all Colab sessions to save compute units.")
    p_stop.add_argument("-s", "--session", default=None)
    p_stop.add_argument("--all", action="store_true")

    return parser


def _parse_extra_json(raw: Optional[str]) -> Dict[str, Any]:
    if not raw:
        return {}
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError("--extra-json must decode to a JSON object.")
    return parsed


def main(argv: Optional[List[str]] = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        cfg = load_config(args.config)
        client = ColabBridgeClient(cfg)

        if args.command == "login":
            cmd = client._base_cmd() + ["sessions"]
            proc = subprocess.run(cmd, env=client._subprocess_env(), check=False)
            return proc.returncode

        if args.command == "doctor":
            result = client.doctor()
            _print_json(result, compact=args.compact)
            return 0 if result.get("ok") else 1

        if args.command == "sessions":
            _print_json(client.list_sessions(), compact=args.compact)
            return 0

        if args.command == "status":
            result = client.status(
                session_name=args.session,
                include_usage=not args.no_usage,
                probe_remote=args.probe,
            )
            _print_json(result, compact=args.compact)
            return 0

        if args.command == "start":
            extra = _parse_extra_json(args.extra_json)
            for key in ("offload_mode", "quantization", "video_vae", "model_dir"):
                val = getattr(args, key, None)
                if val is not None:
                    extra[key] = val
            result = client.start_session(
                session_name=args.session,
                gpu=args.gpu,
                tpu=args.tpu,
                high_mem=args.high_mem,
                install_requirements=args.install_requirements,
                warmup=args.warmup,
                backend=args.backend,
                params=extra,
                force_recreate=args.recreate,
            )
            _print_json(result, compact=args.compact)
            return 0

        if args.command in {"generate", "gen"}:
            params = _parse_extra_json(args.extra_json)
            for key in (
                "model_id",
                "model_dir",
                "negative_prompt",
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
            ):
                val = getattr(args, key, None)
                if val is not None:
                    params[key] = val

            result = client.generate(
                prompt=args.prompt,
                ref_image=args.ref_image,
                output_dir=args.output_dir,
                output_name=args.output_name,
                media_type=args.media_type,
                session_name=args.session,
                gpu=args.gpu,
                backend=args.backend,
                params=params,
                reload_model=args.reload_model,
                auto_start=False if args.no_auto_start else None,
                stop_after=args.stop_after,
            )
            _print_json(result, compact=args.compact)
            return 0

        if args.command == "install":
            result = client.install_packages(
                packages=args.packages or None,
                requirements_file=args.requirement,
                session_name=args.session,
            )
            _print_json(result, compact=args.compact)
            return 0

        if args.command == "restart":
            result = client.restart_kernel(session_name=args.session)
            _print_json(result, compact=args.compact)
            return 0

        if args.command == "stop":
            result = client.stop_session(session_name=args.session, stop_all=args.all)
            _print_json(result, compact=args.compact)
            return 0

        raise ValueError(f"Unknown command: {args.command}")

    except ColabBridgeError as exc:
        err_payload: Dict[str, Any] = {"ok": False, "error": str(exc)}
        if exc.returncode is not None:
            err_payload["returncode"] = exc.returncode
        if exc.remote_traceback:
            err_payload["remote_traceback"] = exc.remote_traceback
        _print_json(err_payload, compact=args.compact)
        return 1
    except Exception as exc:
        _print_json({"ok": False, "error": str(exc)}, compact=args.compact)
        return 1


if __name__ == "__main__":
    sys.exit(main())
