"""Tagger model backends, HuggingFace downloader, local model discovery, and OpenAI-compatible VLM client."""

from __future__ import annotations

import base64
import csv
from dataclasses import dataclass, field
import gc
import io
import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
import urllib.error
import urllib.request

import numpy as np
from PIL import Image
import torch

from tagger_core.pixai_vitdet import ViTDetCls
from tagger_core.preprocess import (
    build_animetimm_transform,
    ensure_rgb,
    preprocess_mldanbooru_onnx,
    preprocess_pixai_v09_nchw,
    preprocess_pixai_v1,
    preprocess_wd_onnx,
    preprocess_wd_timm,
)

# Danbooru category IDs used by SmilingWolf / WD / PixAI CSVs
CATEGORY_ID_MAP = {
    "0": "general",
    "1": "artist",
    "3": "copyright",
    "4": "character",
    "5": "meta",
    "9": "rating",
    "general": "general",
    "artist": "artist",
    "style": "style",
    "copyright": "copyright",
    "character": "character",
    "meta": "meta",
    "rating": "rating",
}

ALL_CATEGORIES = ("general", "character", "copyright", "style", "meta", "artist", "rating")


@dataclass
class TagResult:
    model_name: str
    categories: Dict[str, Dict[str, float]] = field(default_factory=dict)
    nl_caption: str = ""
    default_thresholds: Dict[str, float] = field(default_factory=dict)
    per_tag_thresholds: Optional[Dict[str, float]] = None

    def flat_tags(self, include_rating: bool = False) -> Dict[str, float]:
        out: Dict[str, float] = {}
        for cat, mapping in self.categories.items():
            if cat == "rating" and not include_rating:
                continue
            for tag, score in mapping.items():
                if tag not in out or score > out[tag]:
                    out[tag] = score
        return out

    @property
    def ratings(self) -> Dict[str, float]:
        return dict(self.categories.get("rating", {}))


def get_models_root() -> Path:
    """Resolve reForge's models directory safely without requiring full WebUI init."""
    env_dir = os.environ.get("REFORGE_TAGGER_MODELS_DIR", "").strip()
    if env_dir:
        return Path(env_dir)
    try:
        from modules import paths, shared

        base = getattr(getattr(shared, "cmd_opts", None), "models_dir", None) or getattr(paths, "models_path", None)
        if base:
            return Path(base)
    except Exception:
        pass
    return Path(__file__).resolve().parent.parent / "models"


def get_tagger_models_dir() -> Path:
    root = get_models_root() / "tagger"
    root.mkdir(parents=True, exist_ok=True)
    return root


def resolve_torch_device(device_choice: str = "Auto") -> torch.device:
    """Select torch device without calling nvidia-smi or NVML."""
    choice = (device_choice or "Auto").strip().lower()
    if choice == "cpu":
        return torch.device("cpu")
    try:
        from modules import shared

        if getattr(getattr(shared, "cmd_opts", None), "always_cpu", False):
            return torch.device("cpu")
    except Exception:
        pass
    if choice.startswith("cuda:"):
        if torch.cuda.is_available():
            try:
                idx = int(choice.split(":", 1)[1])
                if 0 <= idx < torch.cuda.device_count():
                    return torch.device(f"cuda:{idx}")
            except Exception:
                pass
    if torch.cuda.is_available():
        try:
            from modules import devices

            dev = devices.get_optimal_device()
            if isinstance(dev, torch.device) and dev.type == "cuda":
                return dev
        except Exception:
            pass
        return torch.device("cuda:0")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def resolve_torch_dtype(device: torch.device, precision: str = "Auto") -> torch.dtype:
    prec = (precision or "Auto").strip().lower()
    if device.type == "cpu":
        return torch.float32
    if prec == "fp32":
        return torch.float32
    if prec == "bf16":
        return torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    if prec == "fp16":
        return torch.float16
    if device.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


def available_devices() -> List[str]:
    devs = ["Auto", "CPU"]
    if torch.cuda.is_available():
        try:
            n = torch.cuda.device_count()
            for i in range(n):
                devs.append(f"cuda:{i}")
        except Exception:
            pass
    return devs


def free_vram() -> None:
    gc.collect()
    try:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
    try:
        import comfy.model_management as mm

        mm.soft_empty_cache()
    except Exception:
        pass


def load_selected_tags_csv(csv_path: Path) -> Tuple[List[str], List[str], Optional[Dict[str, float]]]:
    """Read WD / PixAI / AnimeTIMM selected_tags.csv using stdlib csv (zero pandas dependency)."""
    names: List[str] = []
    categories: List[str] = []
    best_thresholds: Dict[str, float] = {}
    has_thresholds = False

    with open(csv_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            raw_name = (row.get("name") or "").strip()
            if not raw_name:
                continue
            raw_cat = str(row.get("category", "0")).strip().lower()
            if raw_name.startswith("rating:"):
                cat = "rating"
                name = raw_name[len("rating:") :]
            else:
                cat = CATEGORY_ID_MAP.get(raw_cat, "general")
                name = raw_name
            names.append(name)
            categories.append(cat)
            bt = row.get("best_threshold")
            if bt is not None and str(bt).strip() != "":
                try:
                    best_thresholds[name] = float(bt)
                    has_thresholds = True
                except ValueError:
                    pass

    return names, categories, (best_thresholds if has_thresholds else None)


def _hf_download_to_dir(repo_id: str, filename: str, local_dir: Path) -> Path:
    target = local_dir / filename
    if target.is_file() and target.stat().st_size > 0:
        return target
    local_dir.mkdir(parents=True, exist_ok=True)
    from huggingface_hub import hf_hub_download

    try:
        downloaded = hf_hub_download(
            repo_id=repo_id,
            filename=filename,
            local_dir=str(local_dir),
        )
        return Path(downloaded)
    except Exception as exc:
        msg = str(exc)
        if "401" in msg or "403" in msg or "gated" in msg.lower():
            raise RuntimeError(
                f"Repository '{repo_id}' requires Hugging Face authentication. "
                f"Set HF_TOKEN or place the model files manually in '{local_dir}'."
            ) from exc
        raise


def _scores_to_categories(
    names: List[str],
    categories: List[str],
    probs: np.ndarray,
    min_store: float = 0.01,
) -> Dict[str, Dict[str, float]]:
    result: Dict[str, Dict[str, float]] = {}
    n = min(len(names), len(probs))
    for i in range(n):
        p = float(probs[i])
        cat = categories[i]
        if cat != "rating" and p < min_store:
            continue
        bucket = result.setdefault(cat, {})
        bucket[names[i]] = p
    return result


class BaseInterrogator:
    backend_label: str = "PyTorch"

    def __init__(
        self,
        key: str,
        display_name: str,
        default_thresholds: Optional[Dict[str, float]] = None,
    ) -> None:
        self.key = key
        self.display_name = display_name
        self.default_thresholds = default_thresholds or {"general": 0.35, "character": 0.85}
        self._loaded = False
        self._device: Optional[torch.device] = None
        self._dtype: Optional[torch.dtype] = None

    @property
    def is_loaded(self) -> bool:
        return self._loaded

    def load(self, device_choice: str = "Auto", precision: str = "Auto") -> None:
        raise NotImplementedError

    def unload(self) -> None:
        self._loaded = False
        self._device = None
        self._dtype = None
        free_vram()

    def interrogate(self, image: Image.Image, device_choice: str = "Auto", precision: str = "Auto") -> TagResult:
        raise NotImplementedError


class TimmWDInterrogator(BaseInterrogator):
    """Native PyTorch timm + safetensors loader for SmilingWolf WD v3 and wd-eva02-tagger-2026-canary."""

    backend_label = "PyTorch (timm)"

    def __init__(
        self,
        key: str,
        display_name: str,
        repo_id: str,
        local_dir: Optional[Path] = None,
        default_thresholds: Optional[Dict[str, float]] = None,
        bgr: bool = True,
    ) -> None:
        super().__init__(key, display_name, default_thresholds)
        self.repo_id = repo_id
        self.local_dir = local_dir
        self.bgr = bgr
        self.model: Optional[torch.nn.Module] = None
        self.tag_names: List[str] = []
        self.tag_categories: List[str] = []
        self.per_tag_thresholds: Optional[Dict[str, float]] = None
        self.input_size: int = 448
        self.mean: Tuple[float, float, float] = (0.5, 0.5, 0.5)
        self.std: Tuple[float, float, float] = (0.5, 0.5, 0.5)

    def _model_dir(self) -> Path:
        if self.local_dir is not None:
            return self.local_dir
        return get_tagger_models_dir() / self.key

    def load(self, device_choice: str = "Auto", precision: str = "Auto") -> None:
        import timm
        from safetensors.torch import load_file

        device = resolve_torch_device(device_choice)
        dtype = resolve_torch_dtype(device, precision)
        if self._loaded and self.model is not None and self._device == device and self._dtype == dtype:
            return
        if self._loaded:
            self.unload()

        mdir = self._model_dir()
        cfg_path = _hf_download_to_dir(self.repo_id, "config.json", mdir)
        weights_path = _hf_download_to_dir(self.repo_id, "model.safetensors", mdir)
        tags_path = _hf_download_to_dir(self.repo_id, "selected_tags.csv", mdir)

        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        arch = cfg["architecture"]
        num_classes = int(cfg["num_classes"])
        model_args = dict(cfg.get("model_args") or {})
        pcfg = cfg.get("pretrained_cfg") or {}
        in_sz = pcfg.get("input_size")
        if isinstance(in_sz, list) and len(in_sz) >= 2:
            self.input_size = int(in_sz[-1])
        else:
            self.input_size = int(model_args.get("img_size", 448))
        if isinstance(pcfg.get("mean"), list) and len(pcfg["mean"]) == 3:
            self.mean = tuple(float(x) for x in pcfg["mean"])
        if isinstance(pcfg.get("std"), list) and len(pcfg["std"]) == 3:
            self.std = tuple(float(x) for x in pcfg["std"])

        model = timm.create_model(arch, pretrained=False, num_classes=num_classes, **model_args)
        state = load_file(str(weights_path), device="cpu")
        model.load_state_dict(state, strict=True)
        del state
        model.eval().to(device=device, dtype=dtype)

        self.tag_names, self.tag_categories, self.per_tag_thresholds = load_selected_tags_csv(tags_path)
        self.model = model
        self._device = device
        self._dtype = dtype
        self._loaded = True

    def unload(self) -> None:
        if self.model is not None:
            del self.model
            self.model = None
        super().unload()

    def interrogate(self, image: Image.Image, device_choice: str = "Auto", precision: str = "Auto") -> TagResult:
        self.load(device_choice, precision)
        assert self.model is not None and self._device is not None and self._dtype is not None
        x = preprocess_wd_timm(image, size=self.input_size, mean=self.mean, std=self.std, bgr=self.bgr)
        x = x.to(device=self._device, dtype=self._dtype)
        with torch.inference_mode():
            logits = self.model(x)
            probs = torch.sigmoid(logits.float())[0].cpu().numpy()
        cats = _scores_to_categories(self.tag_names, self.tag_categories, probs)
        return TagResult(
            model_name=self.display_name,
            categories=cats,
            default_thresholds=dict(self.default_thresholds),
            per_tag_thresholds=self.per_tag_thresholds,
        )


class PixAIV1Interrogator(BaseInterrogator):
    """Native PyTorch ViTDetCls loader for pixai-labs/pixai-tagger-v1.0 (30,877 tags, 6 categories, zero trust_remote_code)."""

    backend_label = "PyTorch (ViTDetCls)"

    def __init__(
        self,
        key: str = "pixai-tagger-v1.0",
        display_name: str = "PixAI Tagger v1.0 (30.8k tags, 1008px)",
        repo_id: str = "pixai-labs/pixai-tagger-v1.0",
        local_dir: Optional[Path] = None,
    ) -> None:
        super().__init__(
            key,
            display_name,
            default_thresholds={
                "general": 0.17,
                "character": 0.27,
                "copyright": 0.24,
                "style": 0.15,
                "meta": 0.17,
                "rating": 0.41,
            },
        )
        self.repo_id = repo_id
        self.local_dir = local_dir
        self.model: Optional[ViTDetCls] = None
        self.tags: List[str] = []
        self.tags_split: List[Tuple[str, int]] = []
        self.input_size: int = 1008

    def _model_dir(self) -> Path:
        return self.local_dir if self.local_dir is not None else (get_tagger_models_dir() / self.key)

    def load(self, device_choice: str = "Auto", precision: str = "Auto") -> None:
        from safetensors.torch import load_file

        device = resolve_torch_device(device_choice)
        dtype = resolve_torch_dtype(device, precision)
        if self._loaded and self.model is not None and self._device == device and self._dtype == dtype:
            return
        if self._loaded:
            self.unload()

        mdir = self._model_dir()
        cfg_path = _hf_download_to_dir(self.repo_id, "config.json", mdir)
        weights_path = _hf_download_to_dir(self.repo_id, "model.safetensors", mdir)

        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        self.input_size = int(cfg.get("img_size", 1008))
        self.tags = list(cfg.get("tags") or [])
        self.tags_split = [(str(c), int(n)) for c, n in (cfg.get("tags_split") or [])]
        if isinstance(cfg.get("category_best_threshold"), dict):
            self.default_thresholds = {k: float(v) for k, v in cfg["category_best_threshold"].items()}

        with torch.device("meta"):
            model = ViTDetCls(cfg)
        state = load_file(str(weights_path), device="cpu")
        # Cast only real weights. Module.to(dtype=...) would discard the
        # imaginary part of the complex64 RoPE rotations, even for fp32.
        for name, tensor in state.items():
            if tensor.is_floating_point():
                state[name] = tensor.to(device=device, dtype=dtype)
        model.load_state_dict(state, strict=True, assign=True)
        del state
        model.refresh_rope_buffers()
        model.eval().to(device=device)

        self.model = model
        self._device = device
        self._dtype = dtype
        self._loaded = True

    def unload(self) -> None:
        if self.model is not None:
            del self.model
            self.model = None
        super().unload()

    def interrogate(self, image: Image.Image, device_choice: str = "Auto", precision: str = "Auto") -> TagResult:
        self.load(device_choice, precision)
        assert self.model is not None and self._device is not None and self._dtype is not None
        x = preprocess_pixai_v1(image, size=self.input_size).to(device=self._device, dtype=self._dtype)
        with torch.inference_mode():
            logits = self.model(x)
            probs = torch.sigmoid(logits.float())[0].cpu().numpy()

        cats: Dict[str, Dict[str, float]] = {}
        offset = 0
        for cat_name, count in self.tags_split:
            end = min(offset + count, len(self.tags), len(probs))
            bucket: Dict[str, float] = {}
            for i in range(offset, end):
                p = float(probs[i])
                if cat_name != "rating" and p < 0.01:
                    continue
                tag = self.tags[i]
                if cat_name == "rating" and tag.startswith("rating:"):
                    tag = tag[len("rating:") :]
                bucket[tag] = p
            cats[cat_name] = bucket
            offset += count

        return TagResult(
            model_name=self.display_name,
            categories=cats,
            default_thresholds=dict(self.default_thresholds),
        )


class AnimeTimmInterrogator(BaseInterrogator):
    """Native PyTorch timm loader for animetimm models (e.g. animetimm/convnextv2_huge.dbv4-full) without dghs-imgutils."""

    backend_label = "PyTorch (AnimeTIMM)"

    def __init__(
        self,
        key: str,
        display_name: str,
        repo_id: str,
        local_dir: Optional[Path] = None,
    ) -> None:
        super().__init__(key, display_name, default_thresholds={"general": 0.35, "character": 0.75})
        self.repo_id = repo_id
        self.local_dir = local_dir
        self.model: Optional[torch.nn.Module] = None
        self.transform: Optional[Callable[[Image.Image], torch.Tensor]] = None
        self.tag_names: List[str] = []
        self.tag_categories: List[str] = []
        self.per_tag_thresholds: Optional[Dict[str, float]] = None

    def _model_dir(self) -> Path:
        return self.local_dir if self.local_dir is not None else (get_tagger_models_dir() / self.key)

    def load(self, device_choice: str = "Auto", precision: str = "Auto") -> None:
        import timm
        from safetensors.torch import load_file

        device = resolve_torch_device(device_choice)
        dtype = resolve_torch_dtype(device, precision)
        if self._loaded and self.model is not None and self._device == device and self._dtype == dtype:
            return
        if self._loaded:
            self.unload()

        mdir = self._model_dir()
        cfg_path = _hf_download_to_dir(self.repo_id, "config.json", mdir)
        weights_path = _hf_download_to_dir(self.repo_id, "model.safetensors", mdir)
        tags_path = _hf_download_to_dir(self.repo_id, "selected_tags.csv", mdir)
        prep_path = _hf_download_to_dir(self.repo_id, "preprocess.json", mdir)

        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        prep_json = json.loads(prep_path.read_text(encoding="utf-8"))
        self.transform = build_animetimm_transform(prep_json.get("test") or prep_json.get("val") or [])

        model = timm.create_model(
            cfg["architecture"],
            pretrained=False,
            num_classes=int(cfg["num_classes"]),
            **dict(cfg.get("model_args") or {}),
        )
        state = load_file(str(weights_path), device="cpu")
        model.load_state_dict(state, strict=True)
        del state
        model.eval().to(device=device, dtype=dtype)

        self.tag_names, self.tag_categories, self.per_tag_thresholds = load_selected_tags_csv(tags_path)
        self.model = model
        self._device = device
        self._dtype = dtype
        self._loaded = True

    def unload(self) -> None:
        if self.model is not None:
            del self.model
            self.model = None
        self.transform = None
        super().unload()

    def interrogate(self, image: Image.Image, device_choice: str = "Auto", precision: str = "Auto") -> TagResult:
        self.load(device_choice, precision)
        assert self.model is not None and self.transform is not None and self._device is not None and self._dtype is not None
        x = self.transform(ensure_rgb(image)).unsqueeze(0).to(device=self._device, dtype=self._dtype)
        with torch.inference_mode():
            logits = self.model(x)
            probs = torch.sigmoid(logits.float())[0].cpu().numpy()
        cats = _scores_to_categories(self.tag_names, self.tag_categories, probs)
        return TagResult(
            model_name=self.display_name,
            categories=cats,
            default_thresholds=dict(self.default_thresholds),
            per_tag_thresholds=self.per_tag_thresholds,
        )


def _import_ort():
    try:
        import onnxruntime as ort

        return ort
    except ImportError as exc:
        raise RuntimeError(
            "This legacy ONNX model requires 'onnxruntime' (or 'onnxruntime-gpu'), which is optional in reForge. "
            "Either use a native PyTorch model (WD v3, 2026 Canary, PixAI v1.0) or install onnxruntime."
        ) from exc


def _ort_providers(device_choice: str) -> List[Any]:
    ort = _import_ort()
    avail = set(ort.get_available_providers())
    choice = (device_choice or "Auto").strip().lower()
    if choice == "cpu" or "CUDAExecutionProvider" not in avail:
        return ["CPUExecutionProvider"]
    dev_id = 0
    if choice.startswith("cuda:"):
        try:
            dev_id = int(choice.split(":", 1)[1])
        except ValueError:
            dev_id = 0
    return [("CUDAExecutionProvider", {"device_id": dev_id}), "CPUExecutionProvider"]


class OnnxTagInterrogator(BaseInterrogator):
    """Optional ONNX Runtime loader supporting legacy WD14 v1/v2, PixAI v0.9 ONNX, ML-Danbooru, and local .onnx drop-ins."""

    backend_label = "ONNX (optional)"

    def __init__(
        self,
        key: str,
        display_name: str,
        repo_id: Optional[str] = None,
        model_filename: str = "model.onnx",
        tags_filename: str = "selected_tags.csv",
        local_model: Optional[Path] = None,
        local_tags: Optional[Path] = None,
        style: str = "auto",  # 'auto' | 'wd' | 'pixai_v09' | 'mldanbooru'
        default_thresholds: Optional[Dict[str, float]] = None,
    ) -> None:
        super().__init__(key, display_name, default_thresholds)
        self.repo_id = repo_id
        self.model_filename = model_filename
        self.tags_filename = tags_filename
        self.local_model = local_model
        self.local_tags = local_tags
        self.style = style
        self.session: Any = None
        self.tag_names: List[str] = []
        self.tag_categories: List[str] = []
        self.per_tag_thresholds: Optional[Dict[str, float]] = None
        self._active_device_choice: str = ""

    def _resolve_paths(self) -> Tuple[Path, Path]:
        if self.local_model and self.local_tags:
            return self.local_model, self.local_tags
        assert self.repo_id, f"Missing repo_id for ONNX interrogator {self.key}"
        mdir = get_tagger_models_dir() / self.key
        mpath = _hf_download_to_dir(self.repo_id, self.model_filename, mdir)
        tpath = _hf_download_to_dir(self.repo_id, self.tags_filename, mdir)
        return mpath, tpath

    def load(self, device_choice: str = "Auto", precision: str = "Auto") -> None:
        if self._loaded and self.session is not None and self._active_device_choice == device_choice:
            return
        if self._loaded:
            self.unload()
        ort = _import_ort()
        mpath, tpath = self._resolve_paths()
        self.session = ort.InferenceSession(str(mpath), providers=_ort_providers(device_choice))
        if tpath.suffix.lower() == ".json":
            data = json.loads(tpath.read_text(encoding="utf-8"))
            if isinstance(data, dict) and "tags" in data and isinstance(data["tags"], list):
                self.tag_names = [str(x) for x in data["tags"]]
                self.tag_categories = ["general"] * len(self.tag_names)
            elif isinstance(data, dict):
                ordered = sorted(data.items(), key=lambda kv: int(kv[1]) if str(kv[1]).isdigit() else 0)
                self.tag_names = [str(k) for k, _ in ordered]
                self.tag_categories = ["general"] * len(self.tag_names)
            elif isinstance(data, list):
                self.tag_names = [str(x) for x in data]
                self.tag_categories = ["general"] * len(self.tag_names)
        else:
            self.tag_names, self.tag_categories, self.per_tag_thresholds = load_selected_tags_csv(tpath)
        self._active_device_choice = device_choice
        self._loaded = True

    def unload(self) -> None:
        if self.session is not None:
            del self.session
            self.session = None
        self._active_device_choice = ""
        super().unload()

    def interrogate(self, image: Image.Image, device_choice: str = "Auto", precision: str = "Auto") -> TagResult:
        self.load(device_choice, precision)
        inp = self.session.get_inputs()[0]
        shape = inp.shape
        # Determine NHWC vs NCHW layout automatically
        is_nchw = len(shape) == 4 and shape[1] == 3
        if is_nchw:
            size = int(shape[2]) if isinstance(shape[2], int) else 448
        else:
            size = int(shape[1]) if (len(shape) >= 2 and isinstance(shape[1], int)) else 448

        if self.style == "mldanbooru":
            arr = preprocess_mldanbooru_onnx(image, size=size)
        elif self.style == "pixai_v09" or (self.style == "auto" and is_nchw):
            arr = preprocess_pixai_v09_nchw(image, size=size)
        else:
            arr = preprocess_wd_onnx(image, size=size)

        outputs = self.session.get_outputs()
        out_names = [o.name for o in outputs]
        # Prefer 'prediction' output when present (e.g. PixAI v0.9 ONNX exports embedding + logits + prediction)
        if "prediction" in out_names:
            target_out = "prediction"
            raw = self.session.run([target_out], {inp.name: arr})[0][0]
            probs = raw
        else:
            target_out = outputs[0].name
            raw = self.session.run([target_out], {inp.name: arr})[0][0]
            # Apply sigmoid if outputs look like raw logits (outside [0, 1])
            if float(np.min(raw)) < -1e-4 or float(np.max(raw)) > 1.0001 or self.style == "mldanbooru":
                probs = 1.0 / (1.0 + np.exp(-np.clip(raw, -30.0, 30.0)))
            else:
                probs = raw

        cats = _scores_to_categories(self.tag_names, self.tag_categories, probs)
        return TagResult(
            model_name=self.display_name,
            categories=cats,
            default_thresholds=dict(self.default_thresholds),
            per_tag_thresholds=self.per_tag_thresholds,
        )


def call_openai_vlm(
    image: Image.Image,
    endpoint_url: str,
    model_name: str,
    api_key: str,
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.7,
    max_tokens: int = 512,
    booru_tags_context: str = "",
    timeout: int = 120,
) -> str:
    """Call any local or remote OpenAI-compatible VLM server (llama-server, vLLM, Ollama, LM Studio) via stdlib urllib."""
    url = (endpoint_url or "").strip().rstrip("/")
    if not url:
        raise ValueError("VLM endpoint URL is empty (e.g. http://127.0.0.1:8199/v1).")
    if not url.endswith("/chat/completions"):
        url = f"{url}/chat/completions" if url.endswith("/v1") else f"{url}/v1/chat/completions"

    img_rgb = ensure_rgb(image)
    buf = io.BytesIO()
    img_rgb.save(buf, format="JPEG", quality=92)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")

    prompt_text = (user_prompt or "Write a descriptive caption for this image.").strip()
    if booru_tags_context.strip():
        prompt_text = (
            f"{prompt_text}\n\n"
            f"Reference tags detected in this image (use them for accuracy if visually confirmed): "
            f"{booru_tags_context.strip()}"
        )

    messages: List[Dict[str, Any]] = []
    if system_prompt and system_prompt.strip():
        messages.append({"role": "system", "content": system_prompt.strip()})
    messages.append(
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                {"type": "text", "text": prompt_text},
            ],
        }
    )

    payload: Dict[str, Any] = {
        "messages": messages,
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
    }
    if model_name and model_name.strip():
        payload["model"] = model_name.strip()

    headers = {"Content-Type": "application/json"}
    if api_key and api_key.strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"

    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        err_txt = exc.read().decode("utf-8", errors="replace")[:400]
        raise RuntimeError(f"VLM endpoint HTTP {exc.code}: {err_txt}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Could not reach VLM endpoint {url}: {exc.reason}") from exc

    choices = body.get("choices") or []
    if not choices:
        raise RuntimeError(f"VLM endpoint returned no choices: {str(body)[:300]}")
    content = choices[0].get("message", {}).get("content", "")
    if isinstance(content, list):
        content = " ".join(str(p.get("text", "")) for p in content if isinstance(p, dict))
    return str(content).strip()


# ---------------------------------------------------------------------------
# Built-in registry + local folder discovery
# ---------------------------------------------------------------------------

def build_builtin_interrogators() -> Dict[str, BaseInterrogator]:
    reg: Dict[str, BaseInterrogator] = {
        # Modern PyTorch native models (zero extra dependencies)
        "wd-eva02-tagger-2026-canary": TimmWDInterrogator(
            "wd-eva02-tagger-2026-canary",
            "WD EVA02 Tagger 2026 Canary (PyTorch)",
            repo_id="ashen-sensored/wd-eva02-tagger-2026-canary",
            default_thresholds={"general": 0.61, "character": 0.61},
        ),
        "pixai-tagger-v1.0": PixAIV1Interrogator(
            "pixai-tagger-v1.0",
            "PixAI Tagger v1.0 (PyTorch, 30.8k tags)",
            repo_id="pixai-labs/pixai-tagger-v1.0",
        ),
        "wd-eva02-large-v3": TimmWDInterrogator(
            "wd-eva02-large-v3",
            "WD EVA02 Large v3 (PyTorch)",
            repo_id="SmilingWolf/wd-eva02-large-tagger-v3",
        ),
        "wd-vit-large-v3": TimmWDInterrogator(
            "wd-vit-large-v3",
            "WD ViT Large v3 (PyTorch)",
            repo_id="SmilingWolf/wd-vit-large-tagger-v3",
        ),
        "wd-swinv2-v3": TimmWDInterrogator(
            "wd-swinv2-v3",
            "WD SwinV2 v3 (PyTorch)",
            repo_id="SmilingWolf/wd-swinv2-tagger-v3",
        ),
        "wd-convnext-v3": TimmWDInterrogator(
            "wd-convnext-v3",
            "WD ConvNeXt v3 (PyTorch)",
            repo_id="SmilingWolf/wd-convnext-tagger-v3",
        ),
        "wd-vit-v3": TimmWDInterrogator(
            "wd-vit-v3",
            "WD ViT v3 (PyTorch)",
            repo_id="SmilingWolf/wd-vit-tagger-v3",
        ),
        "animetimm-convnextv2-huge-dbv4": AnimeTimmInterrogator(
            "animetimm-convnextv2-huge-dbv4",
            "AnimeTIMM ConvNeXtV2 Huge DBv4 (PyTorch, HF token)",
            repo_id="animetimm/convnextv2_huge.dbv4-full",
        ),
        # Optional ONNX legacy WD14 v1/v2 + ML-Danbooru models
        "wd14-moat-v2": OnnxTagInterrogator(
            "wd14-moat-v2",
            "WD14 MOAT v2 (ONNX)",
            repo_id="SmilingWolf/wd-v1-4-moat-tagger-v2",
            style="wd",
        ),
        "wd14-swinv2-v2": OnnxTagInterrogator(
            "wd14-swinv2-v2",
            "WD14 SwinV2 v2 (ONNX)",
            repo_id="SmilingWolf/wd-v1-4-swinv2-tagger-v2",
            style="wd",
        ),
        "wd14-convnextv2-v2": OnnxTagInterrogator(
            "wd14-convnextv2-v2",
            "WD14 ConvNeXtV2 v2 (ONNX)",
            repo_id="SmilingWolf/wd-v1-4-convnextv2-tagger-v2",
            style="wd",
        ),
        "wd14-convnext-v2": OnnxTagInterrogator(
            "wd14-convnext-v2",
            "WD14 ConvNeXt v2 (ONNX)",
            repo_id="SmilingWolf/wd-v1-4-convnext-tagger-v2",
            style="wd",
        ),
        "wd14-vit-v2": OnnxTagInterrogator(
            "wd14-vit-v2",
            "WD14 ViT v2 (ONNX)",
            repo_id="SmilingWolf/wd-v1-4-vit-tagger-v2",
            style="wd",
        ),
        "wd14-vit-v1": OnnxTagInterrogator(
            "wd14-vit-v1",
            "WD14 ViT v1 (ONNX)",
            repo_id="SmilingWolf/wd-v1-4-vit-tagger",
            style="wd",
        ),
        "wd14-convnext-v1": OnnxTagInterrogator(
            "wd14-convnext-v1",
            "WD14 ConvNeXt v1 (ONNX)",
            repo_id="SmilingWolf/wd-v1-4-convnext-tagger",
            style="wd",
        ),
        "mld-caformer": OnnxTagInterrogator(
            "mld-caformer",
            "ML-Danbooru CaFormer (ONNX)",
            repo_id="deepghs/ml-danbooru-onnx",
            model_filename="ml_caformer_m36_dec-5-97527.onnx",
            tags_filename="classes.json",
            style="mldanbooru",
            default_thresholds={"general": 0.70, "character": 0.70},
        ),
        "mld-tresnetd": OnnxTagInterrogator(
            "mld-tresnetd",
            "ML-Danbooru TResNet-D (ONNX)",
            repo_id="deepghs/ml-danbooru-onnx",
            model_filename="TResnet-D-FLq_ema_6-30000.onnx",
            tags_filename="classes.json",
            style="mldanbooru",
            default_thresholds={"general": 0.70, "character": 0.70},
        ),
    }
    return reg


def discover_local_interrogators(existing: Dict[str, BaseInterrogator]) -> Dict[str, BaseInterrogator]:
    """Scan models/tagger, models/TaggerOnnx, and models/pixai-tagger-v0.9 for user-supplied local models."""
    found: Dict[str, BaseInterrogator] = {}
    root = get_models_root()
    scan_dirs = [root / "tagger", root / "TaggerOnnx", root / "pixai-tagger-v0.9"]

    for base in scan_dirs:
        if not base.is_dir():
            continue
        # Direct folder containing model.onnx + selected_tags.csv (e.g. models/pixai-tagger-v0.9)
        candidates = [base] + sorted(p for p in base.iterdir() if p.is_dir())
        for folder in candidates:
            if folder.name in existing:
                continue
            cfg_p = folder / "config.json"
            sf_p = folder / "model.safetensors"
            csv_p = folder / "selected_tags.csv"
            prep_p = folder / "preprocess.json"
            onnx_files = sorted(folder.glob("*.onnx"))

            key = f"local:{folder.name}"
            if key in existing or key in found:
                continue
            if cfg_p.is_file() and sf_p.is_file():
                try:
                    cfg = json.loads(cfg_p.read_text(encoding="utf-8"))
                except Exception:
                    cfg = {}
                if cfg.get("model_type") == "cls_vitdet" or "ViTDetCls" in (cfg.get("architectures") or []):
                    found[key] = PixAIV1Interrogator(key, f"Local: {folder.name} (PixAI ViTDet)", repo_id="", local_dir=folder)
                elif prep_p.is_file() and csv_p.is_file():
                    found[key] = AnimeTimmInterrogator(key, f"Local: {folder.name} (AnimeTIMM)", repo_id="", local_dir=folder)
                elif csv_p.is_file():
                    found[key] = TimmWDInterrogator(key, f"Local: {folder.name} (PyTorch timm)", repo_id="", local_dir=folder)
            elif onnx_files and (csv_p.is_file() or (folder / "tags.json").is_file() or (folder / "classes.json").is_file()):
                tags_file = csv_p if csv_p.is_file() else ((folder / "tags.json") if (folder / "tags.json").is_file() else (folder / "classes.json"))
                style = "pixai_v09" if "pixai" in folder.name.lower() else "auto"
                defs = {"general": 0.30, "character": 0.80} if style == "pixai_v09" else {"general": 0.35, "character": 0.85}
                found[key] = OnnxTagInterrogator(
                    key,
                    f"Local: {folder.name} (ONNX)",
                    local_model=onnx_files[0],
                    local_tags=tags_file,
                    style=style,
                    default_thresholds=defs,
                )
        # Also detect flat .onnx + .csv pairs directly inside TaggerOnnx/ or tagger/
        for onnx_p in sorted(base.glob("*.onnx")):
            csv_pair = onnx_p.with_suffix(".csv")
            if not csv_pair.is_file():
                continue
            key = f"local:{onnx_p.stem}"
            if key in existing or key in found:
                continue
            found[key] = OnnxTagInterrogator(
                key,
                f"Local: {onnx_p.stem} (ONNX)",
                local_model=onnx_p,
                local_tags=csv_pair,
                style="auto",
            )
    return found


class InterrogatorManager:
    """Thread-safe holder for built-in and local interrogators with explicit VRAM cleanup."""

    def __init__(self) -> None:
        self.registry: Dict[str, BaseInterrogator] = {}
        self.refresh()

    def refresh(self) -> List[str]:
        loaded_objs = {k: v for k, v in self.registry.items() if v.is_loaded}
        reg = build_builtin_interrogators()
        reg.update(discover_local_interrogators(reg))
        for k, obj in loaded_objs.items():
            if k in reg:
                reg[k] = obj
        self.registry = reg
        return self.list_keys()

    def list_keys(self) -> List[str]:
        return list(self.registry.keys())

    def list_choices(self) -> List[Tuple[str, str]]:
        return [(v.display_name, k) for k, v in self.registry.items()]

    def get(self, key: str) -> BaseInterrogator:
        if key not in self.registry:
            self.refresh()
        if key not in self.registry:
            raise KeyError(f"Unknown tagger model: {key}")
        return self.registry[key]

    def unload_all(self) -> List[str]:
        unloaded: List[str] = []
        for k, itr in self.registry.items():
            if itr.is_loaded:
                itr.unload()
                unloaded.append(k)
        free_vram()
        return unloaded


MANAGER = InterrogatorManager()
