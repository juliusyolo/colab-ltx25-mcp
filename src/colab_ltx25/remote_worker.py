"""Remote inference worker executed inside the persistent Google Colab kernel.

Built-in backends:
  - `ltx25`: Official Lightricks LTX-2.5 DistilledPipeline (22B two-stage T2V & I2V
             with native 48kHz synchronized audio, auto-bootstrapped from
             Lightricks/LTX-2, hardware-aware BF16 / fp8-cast + OffloadMode).
  - `demo`:  Zero-weight smoke-test generator (real playable MP4 / PNG) to verify the
             end-to-end Colab pipeline before downloading weights.
  - `custom`: User extension slot (`load_custom_model` + `run_custom_inference`).

Because `colab exec` reattaches to the same IPython kernel across invocations,
`builtins.__colab_ltx25_cache__` preserves the loaded pipeline and ModelRegistry
across requests in the same session.
"""

from __future__ import annotations

import builtins
import importlib
import importlib.metadata
import json
import os
import random
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

RESULT_SENTINEL = "__COLAB_LTX25_RESULT_JSON__:"

LTX2_REPO_URL = "https://github.com/Lightricks/LTX-2.git"
LTX2_REPO_DIR = "/content/LTX-2"
LTX25_DEFAULT_HF_REPO = "Lightricks/LTX-2.5"
LTX25_DEFAULT_MODEL_DIR = "/content/models/ltx-2.5"

# Exact split checkpoint paths verified against Lightricks/LTX-2 ModelPaths.from_split
LTX25_WEIGHT_FILES = {
    "transformer": "diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors",
    "text_encoder": "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors",
    "video_vae_conv": "vae/ltx-2.5-video-vae-conv-bf16.safetensors",
    "video_vae_diffusion": "vae/ltx-2.5-video-vae-bf16.safetensors",
    "audio_vae": "vae/ltx-2.5-audio-vae-bf16.safetensors",
    "spatial_upsampler": "latent_upscale_models/ltx-2.5-latent-spatial-upscaler-x2-bf16-1.0.safetensors",
}

# Packages required by ltx-core + ltx-pipelines (torch/torchvision/torchaudio come from Colab CUDA)
LTX25_PIP_DEPS = [
    "huggingface_hub>=0.30.0",
    "hf_transfer>=0.1.8",
    "transformers>=5.8.0,<5.15",
    "accelerate>=1.0.0",
    "safetensors>=0.4.5",
    "einops>=0.8.0",
    "colour-science>=0.4.4",
    "scipy>=1.14",
    "av>=12.0.0",
    "pillow>=10.0.0",
    "tqdm>=4.66.0",
    "openimageio>=2.5.0",
    "cloudpickle>=3.1",
]


def _get_cache() -> Dict[str, Any]:
    cache = getattr(builtins, "__colab_ltx25_cache__", None)
    if cache is None:
        cache = {}
        setattr(builtins, "__colab_ltx25_cache__", cache)
    return cache


def clear_model_cache() -> None:
    """Release cached models and free CUDA memory if available."""
    cache = _get_cache()
    cache.clear()
    try:
        import gc

        gc.collect()
        import torch  # type: ignore

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _system_ram_gb() -> Optional[float]:
    try:
        if hasattr(os, "sysconf"):
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and page_size > 0:
                return round((pages * page_size) / (1024**3), 2)
    except Exception:
        pass
    return None


def _probe_runtime() -> Dict[str, Any]:
    """Collect lightweight hardware info from the Colab VM."""
    info: Dict[str, Any] = {
        "python": sys.version.split()[0],
        "cwd": os.getcwd(),
        "ram_total_gb": _system_ram_gb(),
        "cuda_available": False,
        "gpu_name": None,
        "vram_total_gb": None,
    }
    try:
        usage = shutil.disk_usage("/content" if os.path.isdir("/content") else ".")
        info["disk_free_gb"] = round(usage.free / (1024**3), 2)
    except Exception:
        pass

    try:
        import torch  # type: ignore

        info["torch_version"] = getattr(torch, "__version__", None)
        if torch.cuda.is_available():
            info["cuda_available"] = True
            info["gpu_name"] = torch.cuda.get_device_name(0)
            props = torch.cuda.get_device_properties(0)
            info["vram_total_gb"] = round(props.total_memory / (1024**3), 2)
    except Exception:
        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total",
                    "--format=csv,noheader",
                ],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                info["cuda_available"] = True
                info["gpu_name"] = proc.stdout.strip().splitlines()[0]
        except Exception:
            pass
    return info


def snap_ltx25_resolution(width: int, height: int, divisor: int = 64) -> Tuple[int, int]:
    """Snap width/height to nearest multiples of `divisor` (64 for two-stage DistilledPipeline)."""
    if divisor <= 0:
        raise ValueError("divisor must be positive")
    min_dim = max(128, divisor * 2)
    w = max(min_dim, int(round(int(width) / divisor)) * divisor)
    h = max(min_dim, int(round(int(height) / divisor)) * divisor)
    return w, h


def resolve_ltx25_num_frames(
    num_frames: Optional[int],
    duration: Optional[float],
    fps: float = 24.0,
    time_scale: int = 8,
) -> int:
    """Resolve frame count onto the LTX-2.5 causal VAE temporal grid `k * 8 + 1`."""
    if num_frames is not None:
        raw = int(num_frames)
    else:
        dur = float(duration) if duration is not None else 5.0
        raw = int(round(dur * float(fps))) + 1
    if raw <= time_scale + 1:
        return time_scale + 1
    return ((raw - 1) // time_scale) * time_scale + 1


def select_ltx25_memory_profile(
    vram_gb: Optional[float],
    ram_gb: Optional[float],
    *,
    requested_offload: str = "auto",
    requested_quantization: str = "auto",
    requested_video_vae: str = "auto",
    gpu_name: Optional[str] = None,
) -> Dict[str, str]:
    """Choose safe & fast offload/quantization/VAE settings for the detected Colab GPU."""
    offload = (requested_offload or "auto").strip().lower()
    quant = (requested_quantization or "auto").strip().lower()
    vae = (requested_video_vae or "auto").strip().lower()

    if offload not in {"auto", "none", "cpu", "disk"}:
        raise ValueError(f"Invalid offload_mode '{offload}'. Expected auto|none|cpu|disk.")
    if quant not in {"auto", "none", "fp8-cast", "fp8-scaled-mm"}:
        raise ValueError(
            f"Invalid quantization '{quant}'. Expected auto|none|fp8-cast|fp8-scaled-mm."
        )
    if vae not in {"auto", "conv", "diffusion"}:
        raise ValueError(f"Invalid video_vae '{vae}'. Expected auto|conv|diffusion.")

    high_vram = vram_gb is not None and vram_gb >= 75.0
    low_ram = ram_gb is not None and ram_gb < 42.0

    if offload == "auto":
        if high_vram:
            offload = "none"
        elif low_ram:
            offload = "disk"
        else:
            offload = "cpu"

    if quant == "auto":
        if high_vram:
            quant = "none"
        else:
            quant = "fp8-cast"

    if vae == "auto":
        vae = "conv"

    return {
        "offload_mode": offload,
        "quantization": quant,
        "video_vae": vae,
        "gpu_name": gpu_name or "unknown",
    }


def _parse_ver_tuple(ver_str: str) -> Tuple[int, ...]:
    nums: List[int] = []
    for part in ver_str.split("."):
        digits = ""
        for ch in part:
            if ch.isdigit():
                digits += ch
            else:
                break
        if digits:
            nums.append(int(digits))
        else:
            break
    return tuple(nums)


def _needs_ltx25_deps_install() -> bool:
    """Check if required LTX-2.5 Python packages are missing or out of range."""
    checks = {
        "huggingface_hub": (0, 30),
        "transformers": (5, 8),
        "accelerate": (1, 0),
        "safetensors": (0, 4),
        "einops": (0, 7),
        "colour-science": (0, 4),
        "scipy": (1, 14),
        "av": (12, 0),
        "cloudpickle": (3, 1),
    }
    for pkg, min_ver in checks.items():
        try:
            installed = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            return True
        vt = _parse_ver_tuple(installed)
        if vt < min_ver:
            return True
        if pkg == "transformers" and vt >= (5, 15):
            return True

    try:
        import OpenImageIO  # noqa: F401
    except Exception:
        return True
    return False


def _ensure_ltx2_installed(repo_dir: str = LTX2_REPO_DIR) -> None:
    """Ensure Lightricks/LTX-2 packages and dependencies are importable in this kernel."""
    core_src = os.path.join(repo_dir, "packages", "ltx-core", "src")
    pipe_src = os.path.join(repo_dir, "packages", "ltx-pipelines", "src")

    for p in (core_src, pipe_src):
        if os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)

    try:
        if not _needs_ltx25_deps_install():
            import ltx_core  # noqa: F401
            import ltx_pipelines.distilled  # noqa: F401

            return
    except Exception:
        pass

    if not os.path.isdir(pipe_src):
        print(f"[colab-ltx25] Cloning {LTX2_REPO_URL} -> {repo_dir} ...", flush=True)
        Path(repo_dir).parent.mkdir(parents=True, exist_ok=True)
        proc = subprocess.run(
            ["git", "clone", "--depth", "1", LTX2_REPO_URL, repo_dir],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Failed to clone Lightricks/LTX-2: {proc.stderr[-800:]}")

    if _needs_ltx25_deps_install():
        print("[colab-ltx25] Installing LTX-2.5 Python dependencies...", flush=True)
        uv_bin = shutil.which("uv")
        if uv_bin:
            cmd = [uv_bin, "pip", "install", "--python", sys.executable, "--quiet"] + LTX25_PIP_DEPS
        else:
            cmd = [sys.executable, "-m", "pip", "install", "-q"] + LTX25_PIP_DEPS
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            if uv_bin:
                cmd = [sys.executable, "-m", "pip", "install", "-q"] + LTX25_PIP_DEPS
                proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if proc.returncode != 0:
                raise RuntimeError(
                    f"Failed to install LTX-2.5 dependencies:\n{proc.stderr[-1200:]}"
                )
        importlib.invalidate_caches()

    for p in (core_src, pipe_src):
        if p not in sys.path:
            sys.path.insert(0, p)

    import torch  # type: ignore

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU is not available in this Colab session. Start a GPU session "
            "(recommended: gpu='A100', 'H100', 'L4', or 'AUTO')."
        )

    import ltx_pipelines.distilled  # noqa: F401

    print("[colab-ltx25] Lightricks/LTX-2 runtime is ready.", flush=True)


def _ensure_ltx25_weights(
    *,
    repo_id: str,
    model_dir: str,
    video_vae_kind: str,
    params: Dict[str, Any],
) -> Dict[str, str]:
    """Ensure all 5 split LTX-2.5 Distilled checkpoint files exist locally on the VM."""
    vae_key = "video_vae_diffusion" if video_vae_kind == "diffusion" else "video_vae_conv"
    wanted_rel = {
        "transformer": LTX25_WEIGHT_FILES["transformer"],
        "text_encoder": LTX25_WEIGHT_FILES["text_encoder"],
        "video_vae": LTX25_WEIGHT_FILES[vae_key],
        "audio_vae": LTX25_WEIGHT_FILES["audio_vae"],
        "spatial_upsampler": LTX25_WEIGHT_FILES["spatial_upsampler"],
    }

    resolved: Dict[str, str] = {}
    missing: List[Tuple[str, str]] = []

    for comp, rel_path in wanted_rel.items():
        override = params.get(f"{comp}_path")
        if override:
            if not os.path.isfile(str(override)):
                raise FileNotFoundError(
                    f"Explicit {comp}_path does not exist on Colab VM: {override}"
                )
            resolved[comp] = str(override)
            continue

        local_file = os.path.join(model_dir, rel_path)
        resolved[comp] = local_file
        if not os.path.isfile(local_file):
            missing.append((comp, rel_path))

    if not missing:
        print(f"[colab-ltx25] All LTX-2.5 weights already present in {model_dir}", flush=True)
        return resolved

    Path(model_dir).mkdir(parents=True, exist_ok=True)
    try:
        free_gb = shutil.disk_usage(model_dir).free / (1024**3)
        if free_gb < 70.0 and any(comp == "transformer" for comp, _ in missing):
            print(
                f"[colab-ltx25] WARNING: Only {free_gb:.1f} GiB free at {model_dir}; "
                "LTX-2.5 BF16 weights need ~66 GiB.",
                flush=True,
            )
    except Exception:
        pass

    hf_token = (
        os.environ.get("HF_TOKEN")
        or os.environ.get("HUGGING_FACE_HUB_TOKEN")
        or None
    )

    from huggingface_hub import hf_hub_download  # type: ignore

    for idx, (comp, rel_path) in enumerate(missing, start=1):
        print(
            f"[colab-ltx25] Downloading ({idx}/{len(missing)}) {repo_id}/{rel_path} ...",
            flush=True,
        )
        try:
            downloaded = hf_hub_download(
                repo_id=repo_id,
                filename=rel_path,
                local_dir=model_dir,
                token=hf_token,
            )
            resolved[comp] = downloaded
        except Exception as exc:
            msg = str(exc)
            if any(code in msg for code in ("401", "403", "GatedRepo", "gated")):
                raise RuntimeError(
                    f"Hugging Face denied access to gated repo '{repo_id}'.\n"
                    "Please:\n"
                    f"1. Accept the model license at https://huggingface.co/{repo_id}\n"
                    "2. Create a Read token (with 'read gated repos' enabled if fine-grained)\n"
                    "3. Set `hfToken` in your Avemo service secrets, set HF_TOKEN, or save it to ~/.cache/huggingface/token."
                ) from exc
            raise

    return resolved


def _load_ltx25_model(params: Dict[str, Any]) -> Dict[str, Any]:
    """Bootstrap LTX-2.5, download split weights if missing, and build DistilledPipeline."""
    repo_dir = str(params.get("ltx2_repo_dir") or LTX2_REPO_DIR)
    repo_id = str(params.get("model_id") or LTX25_DEFAULT_HF_REPO)
    model_dir = str(params.get("model_dir") or LTX25_DEFAULT_MODEL_DIR)

    _ensure_ltx2_installed(repo_dir)
    runtime = _probe_runtime()

    profile = select_ltx25_memory_profile(
        runtime.get("vram_total_gb"),
        runtime.get("ram_total_gb"),
        requested_offload=str(params.get("offload_mode") or "auto"),
        requested_quantization=str(params.get("quantization") or "auto"),
        requested_video_vae=str(params.get("video_vae") or "auto"),
        gpu_name=runtime.get("gpu_name"),
    )
    print(
        f"[colab-ltx25] Hardware: GPU={runtime.get('gpu_name')} "
        f"({runtime.get('vram_total_gb')} GiB VRAM, {runtime.get('ram_total_gb')} GiB RAM) "
        f"-> profile={profile}",
        flush=True,
    )

    paths = _ensure_ltx25_weights(
        repo_id=repo_id,
        model_dir=model_dir,
        video_vae_kind=profile["video_vae"],
        params=params,
    )

    from ltx_core.loader.registry import ModelRegistry  # type: ignore
    from ltx_pipelines.distilled import DistilledPipeline  # type: ignore
    from ltx_pipelines.utils.model_paths import ModelPaths  # type: ignore
    from ltx_pipelines.utils.types import OffloadMode  # type: ignore

    quant_policy = None
    if profile["quantization"] == "fp8-cast":
        from ltx_core.quantization.fp8_cast import build_policy as build_fp8_cast  # type: ignore

        quant_policy = build_fp8_cast(paths["transformer"])
    elif profile["quantization"] == "fp8-scaled-mm":
        from ltx_core.quantization.fp8_scaled_mm import (  # type: ignore
            build_policy as build_fp8_scaled_mm,
        )

        quant_policy = build_fp8_scaled_mm(paths["transformer"])

    offload_map = {
        "none": OffloadMode.NONE,
        "cpu": OffloadMode.CPU,
        "disk": OffloadMode.DISK,
    }
    offload_enum = offload_map[profile["offload_mode"]]

    model_paths = ModelPaths.from_split(
        transformer_path=paths["transformer"],
        text_encoder_path=paths["text_encoder"],
        video_vae_path=paths["video_vae"],
        audio_vae_path=paths["audio_vae"],
    )

    registry = ModelRegistry(cache_models=True, cache_metadata=True)
    pipeline = DistilledPipeline(
        model_paths=model_paths,
        spatial_upsampler_path=paths["spatial_upsampler"],
        loras=[],
        quantization=quant_policy,
        registry=registry,
        offload_mode=offload_enum,
    )

    return {
        "kind": "ltx25",
        "repo_id": repo_id,
        "model_dir": model_dir,
        "paths": paths,
        "profile": profile,
        "pipeline": pipeline,
        "runtime": runtime,
    }


def _run_ltx25_inference(
    bundle: Dict[str, Any],
    prompt: str,
    ref_image_path: Optional[str],
    output_path: str,
    params: Dict[str, Any],
) -> Dict[str, Any]:
    """Execute LTX-2.5 two-stage distilled T2V/I2V generation with synchronized audio."""
    media_type = str(params.get("media_type", "video")).lower()
    if media_type != "video":
        raise ValueError(
            "LTX-2.5 generates synchronized video + audio (.mp4). Use media_type='video'."
        )

    import torch  # type: ignore
    from ltx_core.model.video_vae import AUTO_TILING  # type: ignore
    from ltx_pipelines.utils.media_io import encode_media_segments  # type: ignore
    from ltx_pipelines.utils.types import ImageConditioningInput  # type: ignore

    req_width = int(params.get("width", 1024))
    req_height = int(params.get("height", 576))
    width, height = snap_ltx25_resolution(req_width, req_height, divisor=64)

    fps = float(params.get("fps", 24.0))
    raw_num_frames = params.get("num_frames")
    duration = params.get("duration")
    num_frames = resolve_ltx25_num_frames(
        int(raw_num_frames) if raw_num_frames is not None else None,
        float(duration) if duration is not None else 5.0,
        fps=fps,
    )

    seed = int(params["seed"]) if params.get("seed") is not None else random.randint(0, 2**31 - 1)
    enhance_prompt = bool(params.get("enhance_prompt", False))
    image_strength = float(params.get("image_strength", 1.0))

    images: List[Any] = []
    if ref_image_path:
        images.append(
            ImageConditioningInput.at(
                ref_image_path,
                frame_idx=0,
                strength=image_strength,
            )
        )

    pipeline = bundle["pipeline"]
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    print(
        f"[colab-ltx25] Generating {'I2V' if images else 'T2V'}: "
        f"{width}x{height}, {num_frames} frames @ {fps:.1f}fps, seed={seed}",
        flush=True,
    )

    with torch.inference_mode():
        chunks, actual_frames, _ = pipeline.stream_chunks(
            prompt=prompt,
            seed=seed,
            height=height,
            width=width,
            num_frames=num_frames,
            frame_rate=fps,
            images=images,
            tiling_config=AUTO_TILING,
            enhance_prompt=enhance_prompt,
        )
        encode_media_segments(
            chunks,
            fps=fps,
            output_path=output_path,
            video_chunks_number=None,
        )

    return {
        "model": bundle["repo_id"],
        "mode": "i2v" if images else "t2v",
        "has_audio": True,
        "requested_width": req_width,
        "requested_height": req_height,
        "width": width,
        "height": height,
        "num_frames": int(actual_frames),
        "fps": fps,
        "duration_seconds": round(int(actual_frames) / fps, 2),
        "seed": seed,
        "image_strength": image_strength if images else None,
        "enhance_prompt": enhance_prompt,
        "profile": bundle["profile"],
    }


def load_custom_model(params: Dict[str, Any]) -> Any:
    """Optional user slot for models other than LTX-2.5."""
    raise NotImplementedError(
        "Custom backend is not configured. Use backend='ltx25' for Lightricks LTX-2.5, "
        "or backend='demo' for zero-weight smoke testing."
    )


def run_custom_inference(
    model: Any,
    prompt: str,
    ref_image_path: Optional[str],
    output_path: str,
    params: Dict[str, Any],
) -> Dict[str, Any]:
    raise NotImplementedError("Custom backend is not configured.")


def _load_demo_model(params: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "kind": "demo",
        "loaded_at": time.time(),
        "runtime": _probe_runtime(),
    }


def _generate_demo_image(
    prompt: str,
    ref_image_path: Optional[str],
    output_path: str,
    width: int,
    height: int,
    runtime: Dict[str, Any],
) -> Dict[str, Any]:
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    gpu_label = runtime.get("gpu_name") or "CPU"

    try:
        from PIL import Image, ImageDraw  # type: ignore

        if ref_image_path and os.path.isfile(ref_image_path):
            base = Image.open(ref_image_path).convert("RGB").resize((width, height))
        else:
            base = Image.new("RGB", (width, height), (20, 28, 48))

        draw = ImageDraw.Draw(base)
        bar_h = max(90, height // 5)
        draw.rectangle([(0, height - bar_h), (width, height)], fill=(12, 16, 26))
        lines = [
            f"[Colab Demo] GPU: {gpu_label}",
            f"Prompt: {prompt[:96]}",
            f"Ref: {os.path.basename(ref_image_path) if ref_image_path else 'None'}",
        ]
        y = height - bar_h + 14
        for line in lines:
            draw.text((18, y), line, fill=(235, 240, 255))
            y += 22
        base.save(output_path, format="PNG")
        return {"generator": "demo-pillow", "width": width, "height": height}
    except Exception:
        pass

    import struct
    import zlib

    def _chunk(tag: bytes, data: bytes) -> bytes:
        return (
            struct.pack(">I", len(data))
            + tag
            + data
            + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)
        )

    w, h = min(width, 512), min(height, 512)
    raw_rows = []
    for row in range(h):
        r = int(24 + 40 * row / max(1, h))
        g = int(48 + 60 * row / max(1, h))
        b = 110
        raw_rows.append(b"\x00" + bytes([r, g, b]) * w)
    compressed = zlib.compress(b"".join(raw_rows), level=6)
    png_bytes = (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
        + _chunk(b"IDAT", compressed)
        + _chunk(b"IEND", b"")
    )
    Path(output_path).write_bytes(png_bytes)
    return {"generator": "demo-stdlib-png", "width": w, "height": h}


def _generate_demo_video(
    prompt: str,
    ref_image_path: Optional[str],
    output_path: str,
    width: int,
    height: int,
    duration: float,
    fps: int,
    runtime: Dict[str, Any],
) -> Dict[str, Any]:
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError("`ffmpeg` not found on Colab VM; cannot synthesize demo MP4.")

    w = max(64, int(width) // 2 * 2)
    h = max(64, int(height) // 2 * 2)
    dur = max(1.0, min(float(duration), 30.0))
    fps_val = max(8, min(int(fps), 60))

    if ref_image_path and os.path.isfile(ref_image_path):
        cmd = [
            ffmpeg,
            "-y",
            "-loop",
            "1",
            "-i",
            ref_image_path,
            "-t",
            f"{dur:.2f}",
            "-vf",
            f"scale={w}:{h}:force_original_aspect_ratio=decrease,"
            f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2:color=#101828,"
            f"setsar=1",
            "-r",
            str(fps_val),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            output_path,
        ]
    else:
        cmd = [
            ffmpeg,
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=size={w}x{h}:rate={fps_val}:duration={dur:.2f}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            output_path,
        ]

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg demo synthesis failed: {proc.stderr[-600:]}")

    return {
        "generator": "demo-ffmpeg",
        "width": w,
        "height": h,
        "duration": dur,
        "fps": fps_val,
        "gpu_name": runtime.get("gpu_name"),
    }


def _run_demo_inference(
    model: Dict[str, Any],
    prompt: str,
    ref_image_path: Optional[str],
    output_path: str,
    params: Dict[str, Any],
) -> Dict[str, Any]:
    media_type = str(params.get("media_type", "video")).lower()
    width = int(params.get("width", 768))
    height = int(params.get("height", 432))
    duration = float(params.get("duration", 3.0))
    fps = int(params.get("fps", 24))
    runtime = model.get("runtime") or _probe_runtime()

    if media_type == "image":
        return _generate_demo_image(
            prompt=prompt,
            ref_image_path=ref_image_path,
            output_path=output_path,
            width=width,
            height=height,
            runtime=runtime,
        )

    return _generate_demo_video(
        prompt=prompt,
        ref_image_path=ref_image_path,
        output_path=output_path,
        width=width,
        height=height,
        duration=duration,
        fps=fps,
        runtime=runtime,
    )


class _Heartbeat:
    """Emit periodic stdout lines so `colab exec --timeout` never false-triggers."""

    def __init__(self, label: str, interval_sec: float = 20.0) -> None:
        self.label = label
        self.interval_sec = interval_sec
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._start = 0.0

    def __enter__(self) -> "_Heartbeat":
        self._start = time.time()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def _run(self) -> None:
        while not self._stop.wait(self.interval_sec):
            elapsed = int(time.time() - self._start)
            print(f"[colab-ltx25] {self.label} in progress... ({elapsed}s)", flush=True)

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)


def _build_cache_key(backend: str, params: Dict[str, Any]) -> str:
    if params.get("model_cache_key"):
        return str(params["model_cache_key"])
    if backend == "ltx25":
        return "|".join(
            [
                "ltx25",
                str(params.get("model_id") or LTX25_DEFAULT_HF_REPO),
                str(params.get("model_dir") or LTX25_DEFAULT_MODEL_DIR),
                str(params.get("offload_mode") or "auto"),
                str(params.get("quantization") or "auto"),
                str(params.get("video_vae") or "auto"),
            ]
        )
    return f"{backend}:{params.get('model_id', 'default')}"


def _get_or_load_model(
    backend: str, params: Dict[str, Any], reload_model: bool
) -> Tuple[Any, bool]:
    cache = _get_cache()
    model_key = _build_cache_key(backend, params)

    if reload_model and model_key in cache:
        del cache[model_key]
        clear_model_cache()

    if model_key in cache:
        print(f"[colab-ltx25] Reusing warm cached model '{model_key}'", flush=True)
        return cache[model_key], True

    print(
        f"[colab-ltx25] Loading model '{model_key}' (first call in this kernel)...",
        flush=True,
    )
    t0 = time.time()
    with _Heartbeat(f"loading model {backend}"):
        if backend == "ltx25":
            model = _load_ltx25_model(params)
        elif backend == "demo":
            model = _load_demo_model(params)
        elif backend == "custom":
            model = load_custom_model(params)
        else:
            raise ValueError(
                f"Unknown backend '{backend}'. Expected 'ltx25', 'demo', or 'custom'."
            )
    cache[model_key] = model
    print(
        f"[colab-ltx25] Model '{model_key}' loaded in {time.time() - t0:.2f}s",
        flush=True,
    )
    return model, False


def warmup(job: Dict[str, Any]) -> Dict[str, Any]:
    """Pre-load model weights into the persistent kernel."""
    backend = str(job.get("backend", "ltx25"))
    params = dict(job.get("params") or {})
    reload_model = bool(job.get("reload_model", False))

    t0 = time.time()
    model, cache_hit = _get_or_load_model(backend, params, reload_model)
    out: Dict[str, Any] = {
        "ok": True,
        "action": "warmup",
        "backend": backend,
        "cache_hit": cache_hit,
        "elapsed_seconds": round(time.time() - t0, 3),
        "runtime": _probe_runtime(),
    }
    if isinstance(model, dict) and "profile" in model:
        out["profile"] = model["profile"]
    return out


def run_job(job: Dict[str, Any]) -> Dict[str, Any]:
    """Execute one generation or control job and return structured result."""
    t0 = time.time()
    action = str(job.get("action", "generate"))
    if action == "warmup":
        return warmup(job)
    if action == "probe":
        cache = _get_cache()
        return {
            "ok": True,
            "action": "probe",
            "cached_models": sorted(cache.keys()),
            "runtime": _probe_runtime(),
        }
    if action == "clear_cache":
        clear_model_cache()
        return {"ok": True, "action": "clear_cache", "runtime": _probe_runtime()}

    backend = str(job.get("backend", "ltx25"))
    prompt = str(job.get("prompt") or "")
    ref_image_path = job.get("ref_image_path")
    output_path = str(job["output_path"])
    params = dict(job.get("params") or {})
    reload_model = bool(job.get("reload_model", False))

    if ref_image_path and not os.path.isfile(ref_image_path):
        raise FileNotFoundError(
            f"Uploaded reference image not found on VM: {ref_image_path}"
        )

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    model, cache_hit = _get_or_load_model(backend, params, reload_model)

    print(f"[colab-ltx25] Running inference ({backend}) -> {output_path}", flush=True)
    with _Heartbeat(f"inference ({backend})"):
        if backend == "ltx25":
            meta = _run_ltx25_inference(model, prompt, ref_image_path, output_path, params)
        elif backend == "demo":
            meta = _run_demo_inference(model, prompt, ref_image_path, output_path, params)
        elif backend == "custom":
            meta = run_custom_inference(model, prompt, ref_image_path, output_path, params)
        else:
            raise ValueError(
                f"Unknown backend '{backend}'. Expected 'ltx25', 'demo', or 'custom'."
            )

    if not os.path.isfile(output_path) or os.path.getsize(output_path) == 0:
        raise RuntimeError(
            f"Inference finished without writing a non-empty file at: {output_path}"
        )

    return {
        "ok": True,
        "action": "generate",
        "backend": backend,
        "output_path": output_path,
        "file_size_bytes": os.path.getsize(output_path),
        "cache_hit": cache_hit,
        "elapsed_seconds": round(time.time() - t0, 3),
        "metadata": meta or {},
        "runtime": _probe_runtime(),
    }


def main_from_env() -> None:
    """Entry point invoked by the local bridge via `colab exec`."""
    job_path = os.environ.get("COLAB_LTX25_JOB_PATH") or os.environ.get("LIBTV_JOB_PATH")
    if not job_path:
        raise RuntimeError("Missing COLAB_LTX25_JOB_PATH environment variable.")
    with open(job_path, "r", encoding="utf-8") as fh:
        job = json.load(fh)

    result_path = job.get("result_path")
    try:
        result = run_job(job)
    except Exception as exc:
        import traceback

        result = {
            "ok": False,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }
        if result_path:
            Path(result_path).parent.mkdir(parents=True, exist_ok=True)
            Path(result_path).write_text(
                json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
            )
        print(RESULT_SENTINEL + json.dumps(result, ensure_ascii=False), flush=True)
        raise

    if result_path:
        Path(result_path).parent.mkdir(parents=True, exist_ok=True)
        Path(result_path).write_text(
            json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    print(RESULT_SENTINEL + json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main_from_env()
