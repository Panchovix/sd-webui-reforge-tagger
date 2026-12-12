"""JSON preset persistence for sd-webui-reforge-tagger."""

from __future__ import annotations

import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple

EXT_ROOT = Path(__file__).resolve().parent.parent
PRESETS_DIR = EXT_ROOT / "presets"


def _safe_preset_path(name: str) -> Path:
    cleaned = re.sub(r"[^A-Za-z0-9._ -]+", "_", (name or "").strip()).strip(". ")
    if not cleaned:
        raise ValueError("Preset name cannot be empty.")
    PRESETS_DIR.mkdir(parents=True, exist_ok=True)
    path = (PRESETS_DIR / f"{cleaned}.json").resolve()
    if path.parent != PRESETS_DIR.resolve():
        raise ValueError("Invalid preset name.")
    return path


def list_presets() -> List[str]:
    if not PRESETS_DIR.is_dir():
        return []
    return sorted(p.stem for p in PRESETS_DIR.glob("*.json") if p.is_file())


def save_preset(name: str, data: Dict[str, Any]) -> Tuple[str, List[str]]:
    path = _safe_preset_path(name)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    return path.stem, list_presets()


def load_preset(name: str) -> Optional[Dict[str, Any]]:
    if not name or not name.strip():
        return None
    path = _safe_preset_path(name)
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else None


def delete_preset(name: str) -> Tuple[bool, List[str]]:
    if not name or not name.strip():
        return False, list_presets()
    path = _safe_preset_path(name)
    if path.is_file():
        path.unlink()
        return True, list_presets()
    return False, list_presets()
