"""Image preprocessing pipelines for WD timm/ONNX, PixAI v1.0/v0.9, AnimeTIMM, and ML-Danbooru."""

from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image
import torch
import torchvision.transforms as T
import torchvision.transforms.functional as vF

from tagger_core.pixai_vitdet import rescale_pad_tensor


def ensure_rgb(image: Image.Image, bg_color: Tuple[int, int, int] = (255, 255, 255)) -> Image.Image:
    """Composite alpha onto solid background and return RGB PIL image."""
    if image.mode == "RGB":
        return image
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        canvas = Image.new("RGBA", rgba.size, (*bg_color, 255))
        canvas.alpha_composite(rgba)
        return canvas.convert("RGB")
    return image.convert("RGB")


def pad_to_square_pil(image: Image.Image, pad_color: Tuple[int, int, int] = (255, 255, 255)) -> Image.Image:
    """Center-pad a PIL RGB image to a square canvas without stretching."""
    w, h = image.size
    if w == h:
        return image
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), pad_color)
    canvas.paste(image, ((side - w) // 2, (side - h) // 2))
    return canvas


def preprocess_wd_timm(
    image: Image.Image,
    size: int = 448,
    mean: Tuple[float, float, float] = (0.5, 0.5, 0.5),
    std: Tuple[float, float, float] = (0.5, 0.5, 0.5),
    bgr: bool = True,
) -> torch.Tensor:
    """Preprocessing matching neggles/wdv3-timm for SmilingWolf WD v3 and wd-eva02-tagger-2026-canary.

    1. Alpha composite on white -> RGB
    2. Center white pad to square
    3. Bicubic resize to (size, size)
    4. Tensor [0, 1] -> Normalize(mean, std)
    5. Flip RGB -> BGR (default for SmilingWolf / 2026-canary timm weights)
    """
    img = pad_to_square_pil(ensure_rgb(image, (255, 255, 255)), (255, 255, 255))
    if img.size != (size, size):
        img = img.resize((size, size), resample=Image.Resampling.BICUBIC)
    tensor = vF.to_tensor(img)
    tensor = vF.normalize(tensor, list(mean), list(std))
    if bgr:
        tensor = tensor[[2, 1, 0], :, :]
    return tensor.unsqueeze(0)


def preprocess_wd_onnx(image: Image.Image, size: int = 448) -> np.ndarray:
    """NHWC float32 [0..255] BGR preprocessing for SmilingWolf WD14 v1/v2/v3 ONNX models."""
    img = ensure_rgb(image, (255, 255, 255))
    w, h = img.size
    side = max(w, h, size)
    if w != side or h != side:
        canvas = Image.new("RGB", (side, side), (255, 255, 255))
        canvas.paste(img, ((side - w) // 2, (side - h) // 2))
        img = canvas
    if img.size != (size, size):
        resample = Image.Resampling.BOX if side > size else Image.Resampling.BICUBIC
        img = img.resize((size, size), resample=resample)
    arr = np.asarray(img, dtype=np.float32)[:, :, ::-1]  # RGB -> BGR
    return np.expand_dims(arr, axis=0)


def preprocess_pixai_v1(image: Image.Image, size: int = 1008) -> torch.Tensor:
    """Exact RGB white-alpha + rescale + black-pad + [-1, 1] normalize for PixAI Tagger v1.0."""
    img = ensure_rgb(image, (255, 255, 255))
    tensor = vF.to_tensor(img)
    tensor = rescale_pad_tensor(tensor, size)
    tensor = vF.normalize(tensor, [0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    return tensor.unsqueeze(0)


def preprocess_pixai_v09_nchw(image: Image.Image, size: int = 448) -> np.ndarray:
    """NCHW float32 [-1, 1] RGB preprocessing for PixAI Tagger v0.9 (PyTorch & ONNX)."""
    img = ensure_rgb(image, (255, 255, 255))
    if img.size != (size, size):
        img = img.resize((size, size), resample=Image.Resampling.BICUBIC)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = (arr - 0.5) / 0.5
    arr = np.transpose(arr, (2, 0, 1))
    return np.expand_dims(arr, axis=0)


def preprocess_mldanbooru_onnx(image: Image.Image, size: int = 448) -> np.ndarray:
    """NCHW float32 [0, 1] RGB preprocessing for ML-Danbooru ONNX models."""
    img = ensure_rgb(image, (255, 255, 255))
    if img.size != (size, size):
        img = img.resize((size, size), resample=Image.Resampling.BICUBIC)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = np.transpose(arr, (2, 0, 1))
    return np.expand_dims(arr, axis=0)


class _PadToSquareTransform:
    def __init__(self, fill: Any = (255, 255, 255)):
        if isinstance(fill, (int, float)):
            c = int(round(fill * 255)) if isinstance(fill, float) and fill <= 1.0 else int(fill)
            self.fill = (c, c, c)
        elif isinstance(fill, (list, tuple)) and len(fill) == 3:
            self.fill = tuple(int(round(x * 255)) if isinstance(x, float) and x <= 1.0 else int(x) for x in fill)
        else:
            self.fill = (255, 255, 255)

    def __call__(self, img: Image.Image) -> Image.Image:
        return pad_to_square_pil(ensure_rgb(img, self.fill), self.fill)


_INTERP_MAP = {
    "nearest": T.InterpolationMode.NEAREST,
    "bilinear": T.InterpolationMode.BILINEAR,
    "bicubic": T.InterpolationMode.BICUBIC,
    "box": T.InterpolationMode.BOX,
    "hamming": T.InterpolationMode.HAMMING,
    "lanczos": T.InterpolationMode.LANCZOS,
}


def build_animetimm_transform(preprocess_spec: List[Dict[str, Any]], fallback_size: int = 448) -> T.Compose:
    """Build a pure torchvision transform from animetimm's preprocess.json ['test'] list (no dghs-imgutils needed)."""
    ops: List[Any] = []
    for step in preprocess_spec or []:
        if not isinstance(step, dict):
            continue
        tname = str(step.get("type", "")).lower()
        if tname in ("pad_to_size", "pad_to_square", "pad"):
            fill = step.get("background_color", step.get("fill", (255, 255, 255)))
            ops.append(_PadToSquareTransform(fill))
            sz = step.get("size")
            if sz is not None:
                size_tuple = (int(sz), int(sz)) if isinstance(sz, (int, float)) else tuple(int(x) for x in sz)
                interp = _INTERP_MAP.get(str(step.get("interpolation", "bicubic")).lower(), T.InterpolationMode.BICUBIC)
                ops.append(T.Resize(size_tuple, interpolation=interp, antialias=True))
        elif tname == "resize":
            sz = step.get("size", fallback_size)
            size_val = int(sz) if isinstance(sz, (int, float)) else [int(x) for x in sz]
            interp = _INTERP_MAP.get(str(step.get("interpolation", "bicubic")).lower(), T.InterpolationMode.BICUBIC)
            ops.append(T.Resize(size_val, interpolation=interp, antialias=True))
        elif tname in ("center_crop", "centercrop"):
            sz = step.get("size", fallback_size)
            ops.append(T.CenterCrop(int(sz) if isinstance(sz, (int, float)) else [int(x) for x in sz]))
        elif tname in ("maybe_to_tensor", "to_tensor", "totensor"):
            ops.append(T.ToTensor())
        elif tname == "normalize":
            mean = [float(x) for x in step.get("mean", [0.485, 0.456, 0.406])]
            std = [float(x) for x in step.get("std", [0.229, 0.224, 0.225])]
            ops.append(T.Normalize(mean=mean, std=std))
    if not ops:
        ops = [
            _PadToSquareTransform((255, 255, 255)),
            T.Resize((fallback_size, fallback_size), interpolation=T.InterpolationMode.BICUBIC, antialias=True),
            T.ToTensor(),
            T.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
        ]
    return T.Compose(ops)
