# Colab LTX-2.5 Video Studio (`colab-ltx25-mcp`)

Universal, zero-clone, cross-platform **MCP Server & CLI** that runs **[Lightricks LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5)** (22B two-stage distilled Text-to-Video & Image-to-Video with synchronized 48kHz native audio) on **Google Colab GPUs** and downloads MP4 outputs straight to your machine.

Works out of the box on **macOS, Linux, and Windows** via **`uvx`** — automatically bundling `google-colab-cli`, provisioning Python 3.12+, syncing the remote LTX-2.5 worker, and adapting memory/quantization profiles to whatever Colab GPU you allocate.

---

## Key Features

- **True One-Click Universal Install (`uvx`)**: No manual `git clone`, no local Python venv setup, no hardcoded paths — bundles `google-colab-cli>=0.8.0` directly.
- **Native LTX-2.5 T2V & I2V + 48kHz Synchronized Audio**: Uses upstream [`Lightricks/LTX-2`](https://github.com/Lightricks/LTX-2) `DistilledPipeline` (Stage 1 8 steps + Stage 2 2× spatial upsampler 4 steps). Omit `ref_image` for Text-to-Video; pass any local image path as `ref_image` for Image-to-Video.
- **Smart `AUTO` GPU Capacity Fallback**: When `gpu="AUTO"` (default), automatically walks `A100:hm → A100 → L4:hm → L4 → T4:hm` whenever Google Colab returns HTTP 503 capacity errors.
- **Hardware-Aware Auto-Tuning**:
  - **H100 / A100 80GB**: `OffloadMode.NONE` + full `BF16`
  - **A100 40GB / L4 24GB / T4 15GB High-RAM**: `fp8-cast` + `OffloadMode.CPU` + `conv` Video VAE
  - **Low-RAM VMs**: automatic `OffloadMode.DISK` fallback
- **Persistent Session Caching & Self-Healing**: Keeps the Colab IPython kernel and ~66GB split weights warm across shots, serializes concurrent calls with cross-platform file locks (POSIX `fcntl` + Windows `msvcrt`), and automatically recreates expired/dropped sessions.
- **Works Everywhere**: Avemo Service Marketplace, Claude Desktop/Code, Codex, Antigravity, Cursor, LibTV, or standalone CLI.

---

## One-Click Install

### 1. Avemo Service Marketplace (Recommended)
Install **`Colab LTX-2.5 Video Studio`** (`colab-ltx25`) directly from the **Avemo Service Marketplace**, optionally paste your Hugging Face token into `hfToken`, and click **Install**.

### 2. Any Stdio MCP Host (Claude, Cursor, Codex, LibTV, etc.)
```json
{
  "mcpServers": {
    "colab-ltx25": {
      "command": "uvx",
      "args": [
        "--quiet",
        "--from",
        "git+https://github.com/juliusyolo/colab-ltx25-mcp@v1.0.0",
        "colab-ltx25-mcp"
      ],
      "env": {
        "COLAB_GPU": "AUTO",
        "COLAB_HIGH_MEM": "true",
        "COLAB_OUTPUT_DIR": "~/colab-ltx25-outputs",
        "HF_TOKEN": "hf_your_read_token"
      }
    }
  }
}
```

### 3. Standalone CLI (Zero Clone)
```bash
# One-time Google Colab browser OAuth login
uvx --from git+https://github.com/juliusyolo/colab-ltx25-mcp@v1.0.0 colab-ltx25 login

# Health check (0 Compute Units)
uvx --from git+https://github.com/juliusyolo/colab-ltx25-mcp@v1.0.0 colab-ltx25 doctor

# Generate a 3s 9:16 vertical clip with synchronized audio
uvx --from git+https://github.com/juliusyolo/colab-ltx25-mcp@v1.0.0 colab-ltx25 generate \
  --prompt "9:16 cinematic 35mm tracking shot of rain falling on neon Tokyo asphalt, crisp puddle reflections. Audio: steady rain pattering on pavement and distant city hum." \
  --width 576 --height 1024 --num-frames 73 --fps 24 --seed 42

# Always stop the Colab GPU VM when done to stop Compute Units billing
uvx --from git+https://github.com/juliusyolo/colab-ltx25-mcp@v1.0.0 colab-ltx25 stop --all
```

---

## One-Time Prerequisites

1. **Install [`uv`](https://docs.astral.sh/uv/)** (provides `uvx` on macOS, Linux, and Windows):
   - macOS / Linux: `curl -LsSf https://astral.sh/uv/install.sh | sh`
   - Windows (PowerShell): `powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"`
2. **Sign in to Google Colab once** (interactive browser OAuth):
   ```bash
   uvx --from google-colab-cli colab --auth oauth2 sessions
   ```
3. **Grant Hugging Face access to `Lightricks/LTX-2.5`** (gated model):
   - Visit [https://huggingface.co/Lightricks/LTX-2.5](https://huggingface.co/Lightricks/LTX-2.5) and click **Agree and access**.
   - Create a Read token (if fine-grained, enable **Read access to contents of all public gated repos**).
   - Provide it via Avemo's **`hfToken`** service secret, `HF_TOKEN` env var, or `~/.cache/huggingface/token`.

---

## Exposed MCP Tools

| Tool | Risk | Description |
| :--- | :--- | :--- |
| `colab_doctor` | `read` | Check `colab` CLI, OAuth/ADC auth, Compute Units balance, `HF_TOKEN`, and setup steps |
| `colab_sessions` | `read` | List active Google Colab sessions |
| `colab_status` | `read` | Inspect session status, CU balance, and optional remote GPU/VRAM/cache probe |
| `colab_start_session` | `write` | Start or reuse a persistent Colab GPU VM (`AUTO` fallback `A100 -> L4 -> T4`) with optional warmup |
| `colab_generate` | `write` | Generate synchronized 48kHz audio-video MP4 (T2V or I2V via `ref_image`) and download locally |
| `colab_restart_kernel` | `write` | Clear GPU VRAM while preserving the VM and downloaded 66GB checkpoints |
| `colab_stop_session` | `destructive` | Terminate one or all Colab GPU sessions immediately to stop CU billing |

---

## License

MIT
