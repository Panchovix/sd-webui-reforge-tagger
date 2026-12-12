# reForge Tagger (`sd-webui-reforge-tagger`)

Lightweight Gradio 4 image-tagging extension built for **Stable Diffusion WebUI reForge**.

Runs modern PyTorch taggers natively on GPU (`BF16`/`FP16`/`FP32`) or CPU with **zero extra required dependencies** (uses `torch`, `torchvision`, `timm`, `safetensors`, `huggingface_hub`, and `Pillow` already shipped with reForge).

## Supported Models

### Native PyTorch (zero extra dependencies)
- **WD EVA02 Tagger 2026 Canary** (`ashen-sensored/wd-eva02-tagger-2026-canary`, 16,473 tags, May 2026 cutoff, default threshold `0.61`)
- **PixAI Tagger v1.0** (`pixai-labs/pixai-tagger-v1.0`, 30,877 tags across 6 categories: `general`, `character`, `copyright`, `style`, `meta`, `rating`, 1008px, local Apache-2.0 `ViTDetCls` loader with no `trust_remote_code`)
- **SmilingWolf WD v3 series**: `wd-eva02-large-tagger-v3`, `wd-vit-large-tagger-v3`, `wd-swinv2-tagger-v3`, `wd-convnext-tagger-v3`, `wd-vit-tagger-v3`
- **AnimeTIMM ConvNeXtV2 Huge DBv4** (`animetimm/convnextv2_huge.dbv4-full`, pure `torchvision` transform parser; gated Hugging Face repo requires `HF_TOKEN` or local files in `models/tagger/`)

### Optional ONNX Legacy & Local Models
Only requires `onnxruntime` if selected:
- **SmilingWolf WD 1.4 v1 / v2**: `moat-v2`, `swinv2-v2`, `convnextv2-v2`, `convnext-v2`, `vit-v2`, `vit-v1`, `convnext-v1`
- **ML-Danbooru**: `mld-caformer`, `mld-tresnetd`
- **Local drop-in auto-discovery**: place PyTorch (`config.json` + `model.safetensors` + `selected_tags.csv`) or ONNX (`*.onnx` + `selected_tags.csv` / `tags.json`) taggers under `models/tagger/`, `models/TaggerOnnx/`, or `models/pixai-tagger-v0.9/` and click **Refresh**.

### Optional Natural Language VLM Mixing
Select **OpenAI-Compatible VLM (HTTP)** as Model 2 to combine Booru tags with natural-language captions from any local or remote `llama-server`, `vLLM`, `Ollama`, or `LM Studio` endpoint over standard HTTP (no `vllm` or `ray` packages needed), optionally feeding Model 1's detected tags into the VLM prompt.

## Features
- Dedicated **Tagger** tab with **Single Image** and **Batch Directory** modes (`Skip`, `Overwrite`, `Append`, `Prepend`, recursive traversal, tag frequency summary)
- Direct transfer buttons to **txt2img**, **img2img** (image + tags or tags only), and **inpaint**
- Dual-model merging (Booru + Booru average/max, or Booru + VLM natural language)
- Per-category thresholds (General, Character, Copyright / Series, Style / Artist, Meta, Rating) with auto-filled model defaults on switch, plus independent Danbooru sub-group thresholds and include toggles for **Clothing**, **Camera Angle**, and **Pose** across all Booru models
- Kaomoji-safe underscore replacement, bracket escaping, keep/exclude lists, regex exclude and search/replace, additional tags with configurable insertion point, and JSON presets
- Automatic VRAM unloading after tagging so tagger weights do not compete with loaded diffusion checkpoints
- REST API endpoints: `GET /tagger/v1/interrogators`, `POST /tagger/v1/interrogate`, `POST /tagger/v1/unload`

## Installation
Clone into your reForge `extensions/` folder and restart the WebUI. Models download on demand into `models/tagger/`.
