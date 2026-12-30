#!/usr/bin/env python3
"""CPU unit tests and live reForge Gradio 4 UI/API integration checks for sd-webui-reforge-tagger."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch

EXT_ROOT = Path(__file__).resolve().parent.parent
if str(EXT_ROOT) not in sys.path:
    sys.path.insert(0, str(EXT_ROOT))

from tagger_core.batch import run_batch
from tagger_core.interrogators import (
    MANAGER,
    PixAIV1Interrogator,
    TagResult,
    call_openai_vlm,
    discover_local_interrogators,
)
from tagger_core.pixai_vitdet import ViTDetCls
from tagger_core.postprocess import (
    FilterOptions,
    apply_filters,
    combine_booru_and_nl,
    merge_tag_results,
)
from tagger_core import presets as preset_store
from tagger_core.subgroups import classify_general_subgroup
from tagger_core.preprocess import (
    build_animetimm_transform,
    preprocess_mldanbooru_onnx,
    preprocess_pixai_v09_nchw,
    preprocess_pixai_v1,
    preprocess_wd_onnx,
    preprocess_wd_timm,
)


def test_preprocessors() -> None:
    # Red rectangle (200x100) RGBA with transparent border
    rgba = Image.new("RGBA", (200, 100), (255, 0, 0, 255))
    t_wd = preprocess_wd_timm(rgba, size=448, bgr=True)
    assert tuple(t_wd.shape) == (1, 3, 448, 448), t_wd.shape
    # Center pixel is red -> in BGR normalized [-1, 1] -> B=-1, G=-1, R=+1
    center = t_wd[0, :, 224, 224].tolist()
    assert center[0] < -0.9 and center[1] < -0.9 and center[2] > 0.9, f"Expected BGR red, got {center}"
    # Top padding bar is white -> [+1, +1, +1]
    top_pad = t_wd[0, :, 10, 224].tolist()
    assert all(x > 0.9 for x in top_pad), f"Expected white pad, got {top_pad}"

    arr_onnx = preprocess_wd_onnx(rgba, size=448)
    assert arr_onnx.shape == (1, 448, 448, 3) and arr_onnx.dtype == np.float32
    assert arr_onnx[0, 224, 224, 2] > 250.0 and arr_onnx[0, 224, 224, 0] < 5.0

    # PixAI v1.0: RGB order, black (0 -> -1.0) padding, 1008x1008
    t_p1 = preprocess_pixai_v1(rgba, size=1008)
    assert tuple(t_p1.shape) == (1, 3, 1008, 1008), t_p1.shape
    c_p1 = t_p1[0, :, 504, 504].tolist()
    assert c_p1[0] > 0.9 and c_p1[1] < -0.9 and c_p1[2] < -0.9, f"Expected RGB red, got {c_p1}"
    pad_p1 = t_p1[0, :, 10, 504].tolist()
    assert all(x < -0.9 for x in pad_p1), f"Expected black pad (-1), got {pad_p1}"

    arr_p09 = preprocess_pixai_v09_nchw(rgba, size=448)
    assert arr_p09.shape == (1, 3, 448, 448)
    arr_mld = preprocess_mldanbooru_onnx(rgba, size=448)
    assert arr_mld.shape == (1, 3, 448, 448) and 0.0 <= arr_mld.min() and arr_mld.max() <= 1.0

    tf = build_animetimm_transform(
        [
            {"type": "pad_to_size", "size": 384, "background_color": [255, 255, 255]},
            {"type": "to_tensor"},
            {"type": "normalize", "mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]},
        ]
    )
    out_tf = tf(rgba.convert("RGB"))
    assert tuple(out_tf.shape) == (3, 384, 384)
    print("ok   preprocessors (WD timm BGR, WD ONNX NHWC, PixAI v1.0 RGB black-pad, PixAI v0.9, ML-Danbooru, AnimeTIMM)")


def _tiny_vitdet_config() -> dict:
    return {
        "num_classes": 12,
        "img_size": 56,
        "patch_size": 14,
        "embed_dim": 64,
        "depth": 2,
        "num_heads": 4,
        "mlp_ratio": 2.0,
        "window_size": 2,
        "global_att_blocks": [1],
        "pretrain_img_size": 28,
        "pretrain_use_cls_token": True,
        "retain_cls_token": False,
        "use_abs_pos": True,
        "tile_abs_pos": True,
        "use_rope": True,
        "use_interp_rope": True,
        "ln_pre": True,
        "ln_post": False,
        "bias_patch_embed": False,
    }


def test_vitdet_tiny_forward() -> None:
    m = ViTDetCls(_tiny_vitdet_config()).eval()
    x = torch.randn(1, 3, 56, 56)
    with torch.inference_mode():
        y = m(x)
    assert tuple(y.shape) == (1, 12) and torch.isfinite(y).all()
    print("ok   ViTDetCls forward pass produces finite logits")


def test_pixai_v1_loader_preserves_rope() -> None:
    from safetensors.torch import save_file

    cfg = _tiny_vitdet_config()
    reference = ViTDetCls(cfg).eval()
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        save_file(reference.state_dict(), str(root / "model.safetensors"))
        tagger = PixAIV1Interrogator(local_dir=root)
        # CPU normally forces fp32. Exercise the other weight conversions on CPU too.
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            with patch("tagger_core.interrogators.resolve_torch_dtype", return_value=dtype):
                tagger.load("CPU")
            assert all(p.dtype == dtype for p in tagger.model.parameters())
            for actual, expected in zip(tagger.model.blocks, reference.blocks):
                # Both windowed and global attention need the full complex phase.
                torch.testing.assert_close(actual.attn.freqs_cis, expected.attn.freqs_cis, rtol=0, atol=0)
            if dtype == torch.float32:
                x = torch.randn(1, 3, cfg["img_size"], cfg["img_size"])
                with torch.inference_mode():
                    torch.testing.assert_close(tagger.model(x), reference(x))
    print("ok   PixAI v1.0 loader preserves complex RoPE with fp32/fp16/bf16 weights")


def test_postprocess_and_merge() -> None:
    r1 = TagResult(
        model_name="PixAI v1.0",
        categories={
            "general": {"1girl": 0.98, "long_hair": 0.85, "^_^": 0.72, "watermark": 0.65, "blue_sky": 0.12},
            "character": {"hatsune_miku_(append)": 0.55},
            "copyright": {"vocaloid": 0.60},
            "style": {"anime_coloring": 0.25},
            "meta": {"highres": 0.30},
            "rating": {"general": 0.91, "sensitive": 0.08},
        },
        default_thresholds={"general": 0.17, "character": 0.27, "copyright": 0.24, "style": 0.15, "meta": 0.17, "rating": 0.41},
    )
    opts = FilterOptions(
        use_model_defaults=True,
        replace_underscore=True,
        escape_brackets=True,
        keep_tags="blue sky",
        exclude_tags="watermark",
        exclude_regex="[invalid(",
        additional_tags="masterpiece, best quality",
        insert_position="Start",
    )
    out = apply_filters(r1, opts)
    assert "Invalid exclude regex" in out.warning
    assert out.tags_list[:2] == ["masterpiece", "best quality"], out.tags_list
    assert "1girl" in out.tags_list and "long hair" in out.tags_list
    assert "^_^" in out.tags_list  # kaomoji preserved
    assert r"hatsune miku \(append\)" in out.tags_list
    assert "blue sky" in out.tags_list  # forced via keep_tags below 0.17
    assert "watermark" not in out.tags_list
    assert "general" not in out.tags_list  # rating excluded from prompt by default
    assert out.ratings["general"] == 0.91

    # Dual Booru merge
    r2 = TagResult(
        model_name="WD 2026 Canary",
        categories={"general": {"1girl": 0.90, "solo": 0.88}, "rating": {"general": 0.95}},
        default_thresholds={"general": 0.61},
    )
    merged = merge_tag_results(r1, r2, mode="average")
    assert abs(merged.categories["general"]["1girl"] - 0.94) < 1e-6
    assert abs(merged.categories["general"]["solo"] - 0.88) < 1e-6

    # Booru + NL combine
    assert combine_booru_and_nl("1girl, solo", "A sunlit portrait.", "Booru -> NL", "Comma") == "1girl, solo, A sunlit portrait."
    assert combine_booru_and_nl("1girl, solo", "A sunlit portrait.", "NL -> Booru", "Newline") == "A sunlit portrait.\n1girl, solo"
    print("ok   postprocess (per-category thresholds, kaomojis, bracket escaping, regex safety, keep/exclude, dual merge, NL combine)")


def test_subgroups_and_thresholds() -> None:
    # Classification precision checks (including tricky edge cases)
    assert classify_general_subgroup("blue_cardigan") == "clothing"
    assert classify_general_subgroup("cropped_jacket") == "clothing"
    assert classify_general_subgroup("school_uniform") == "clothing"
    assert classify_general_subgroup("from_above") == "camera"
    assert classify_general_subgroup("cowboy_shot") == "camera"
    assert classify_general_subgroup("cropped_head") == "camera"
    assert classify_general_subgroup("pov_hands") == "camera"
    assert classify_general_subgroup("standing") == "pose"
    assert classify_general_subgroup("arms_up") == "pose"
    assert classify_general_subgroup("looking_at_viewer") == "pose"
    # Non-false-positive checks
    for neg in ("collarbone", "boy_on_top", "muffin_top", "poverty", "blue_eyes", "brown_hair", "bookshelf", "portrait_(object)"):
        assert classify_general_subgroup(neg) is None, f"Unexpected subgroup for {neg}: {classify_general_subgroup(neg)}"

    res = TagResult(
        model_name="PixAI v1.0",
        categories={
            "general": {
                "1girl": 0.95,
                "blue_cardigan": 0.40,
                "from_above": 0.35,
                "arms_up": 0.30,
                "brown_hair": 0.25,
            }
        },
        default_thresholds={"general": 0.17},
    )
    # Custom subgroup thresholds override general even with use_model_defaults=True
    out_strict = apply_filters(
        res,
        FilterOptions(
            use_model_defaults=True,
            use_subgroup_thresholds=True,
            clothing_threshold=0.50,  # drops blue_cardigan (0.40)
            camera_threshold=0.20,    # keeps from_above (0.35)
            pose_threshold=0.45,      # drops arms_up (0.30)
        ),
    )
    assert "blue cardigan" not in out_strict.tags_list
    assert "from above" in out_strict.tags_list
    assert "arms up" not in out_strict.tags_list
    assert "brown hair" in out_strict.tags_list  # still uses model default 0.17
    assert "camera" in out_strict.subgroup_scores

    # Disable clothing subgroup completely
    out_nocloth = apply_filters(
        res,
        FilterOptions(
            use_model_defaults=True,
            enabled_subgroups=("camera", "pose"),
        ),
    )
    assert "blue cardigan" not in out_nocloth.tags_list
    assert "from above" in out_nocloth.tags_list
    assert "arms up" in out_nocloth.tags_list
    print("ok   subgroups (Clothing, Camera Angle, Pose classification, custom thresholds, include toggles)")


def test_presets_and_batch() -> None:
    orig_dir = preset_store.PRESETS_DIR
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        preset_store.PRESETS_DIR = td_path / "presets"
        try:
            saved, choices = preset_store.save_preset("../evil/name!", {"model1": "pixai-tagger-v1.0"})
            assert ".." not in saved and "/" not in saved
            assert saved in choices
            loaded = preset_store.load_preset(saved)
            assert loaded == {"model1": "pixai-tagger-v1.0"}
            ok, choices2 = preset_store.delete_preset(saved)
            assert ok and saved not in choices2
        finally:
            preset_store.PRESETS_DIR = orig_dir

        # Batch directory test
        in_dir = td_path / "imgs"
        sub_dir = in_dir / "sub"
        sub_dir.mkdir(parents=True)
        Image.new("RGB", (64, 64), (10, 20, 30)).save(in_dir / "a.png")
        Image.new("RGB", (64, 64), (40, 50, 60)).save(sub_dir / "b.png")
        (in_dir / "a.txt").write_text("existing tag, 1girl", encoding="utf-8")
        (in_dir / "broken.png").write_bytes(b"not-a-png")

        summary = run_batch(
            input_dir=str(in_dir),
            output_dir="",
            output_ext=".txt",
            recursive=True,
            existing_mode="Append",
            tag_fn=lambda im: ("1girl, solo, blue eyes", ["1girl", "solo", "blue eyes"]),
        )
        assert summary.processed == 2 and summary.failed == 1 and summary.skipped == 0, summary
        a_txt = (in_dir / "a.txt").read_text(encoding="utf-8")
        assert a_txt == "existing tag, 1girl, solo, blue eyes", a_txt
        b_txt = (sub_dir / "b.txt").read_text(encoding="utf-8")
        assert b_txt == "1girl, solo, blue eyes", b_txt
    print("ok   presets (path-traversal safe) and batch directory (recursive, append dedup, corrupt image tolerance)")


def test_openai_vlm_http_client() -> None:
    received = {}

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            ln = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(ln).decode("utf-8"))
            received["path"] = self.path
            received["body"] = body
            resp = {"choices": [{"message": {"content": "A girl holding a ceramic cup in warm sunlight."}}]}
            raw = json.dumps(resp).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def log_message(self, *args):
            pass

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        cap = call_openai_vlm(
            image=Image.new("RGB", (64, 64), (120, 80, 40)),
            endpoint_url=f"http://127.0.0.1:{port}/v1",
            model_name="test-vlm",
            api_key="",
            system_prompt="Be concise.",
            user_prompt="Describe.",
            booru_tags_context="1girl, teacup",
        )
        assert cap == "A girl holding a ceramic cup in warm sunlight."
        assert received["path"] == "/v1/chat/completions"
        user_parts = received["body"]["messages"][-1]["content"]
        assert any("data:image/jpeg;base64," in str(p.get("image_url", {}).get("url", "")) for p in user_parts)
        assert any("1girl, teacup" in str(p.get("text", "")) for p in user_parts)
    finally:
        srv.shutdown()
        srv.server_close()
    print("ok   OpenAI-compatible HTTP VLM client (base64 image + Booru tag injection)")


def test_local_pixai_v09_onnx_if_present() -> None:
    models_env = os.environ.get("REFORGE_TAGGER_TEST_MODELS_DIR", "").strip()
    if not models_env:
        print("skip REFORGE_TAGGER_TEST_MODELS_DIR not set")
        return
    local_models = Path(models_env)
    if not (local_models / "pixai-tagger-v0.9" / "model.onnx").is_file():
        print("skip local pixai-tagger-v0.9 ONNX not present")
        return
    try:
        import onnxruntime  # noqa: F401
    except ImportError:
        print("skip onnxruntime not installed in this CPU venv")
        return

    os.environ["REFORGE_TAGGER_MODELS_DIR"] = str(local_models)
    try:
        found = discover_local_interrogators(MANAGER.registry)
        assert "local:pixai-tagger-v0.9" in found, list(found.keys())
        itr = found["local:pixai-tagger-v0.9"]
        sample_env = os.environ.get("REFORGE_TAGGER_TEST_SAMPLE_IMAGE", "").strip()
        sample_path = Path(sample_env) if sample_env else None
        if sample_path and sample_path.is_file():
            im = Image.open(sample_path).crop((0, 0, 208, 208))
        else:
            im = Image.new("RGB", (256, 256), (180, 140, 120))
        res = itr.interrogate(im, device_choice="CPU")
        itr.unload()
        out = apply_filters(res, FilterOptions(use_model_defaults=True))
        assert len(out.tags_list) > 0, "Expected real tags from local pixai-tagger-v0.9"
        print(f"ok   real CPU inference on local:pixai-tagger-v0.9 ({len(out.tags_list)} tags: {', '.join(out.tags_list[:8])})")
    finally:
        os.environ.pop("REFORGE_TAGGER_MODELS_DIR", None)


def test_reforge_gradio4_ui_integration() -> None:
    reforge_env = os.environ.get("REFORGE_ROOT", "").strip()
    reforge_dir = Path(reforge_env) if reforge_env else EXT_ROOT.parent.parent
    if not (reforge_dir / "modules" / "ui.py").is_file():
        print("skip REFORGE_ROOT not set and parent is not a reForge checkout")
        return
    prev_cwd = os.getcwd()
    os.chdir(reforge_dir)
    try:
        with tempfile.TemporaryDirectory() as data_tmp:
            sys.path.insert(0, str(reforge_dir))
            sys.argv = [
                "test_reforge_tagger",
                "--data-dir",
                data_tmp,
                "--ui-debug-mode",
                "--always-cpu",
                "--skip-load-model-at-start",
                "--disable-all-extensions",
            ]
            import comfy.cli_args

            comfy.cli_args.args.cpu = True
            from modules_forge.initialization import initialize_forge
            import modules.initialize as reforge_init

            initialize_forge()
            reforge_init.imports()
            reforge_init.initialize()
            from modules import infotext_utils, ui

            # Register our extension callbacks manually (since --disable-all-extensions skips loading external extensions)
            import importlib.util

            spec = importlib.util.spec_from_file_location("reforge_tagger_ui", str(EXT_ROOT / "scripts" / "reforge_tagger_ui.py"))
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)

            demo = ui.create_ui()
            cfg = demo.get_config_file()
            elem_ids = {c.get("props", {}).get("elem_id") for c in cfg.get("components", []) if c.get("props", {}).get("elem_id")}
            required = {
                "reforge_tagger_input_image",
                "reforge_tagger_output_tags",
                "reforge_tagger_send_t2i",
                "reforge_tagger_send_i2i",
                "reforge_tagger_send_i2i_tags",
                "reforge_tagger_send_inpaint",
                "reforge_tagger_model1",
                "reforge_tagger_model2",
                "reforge_tagger_reset_thresh",
                "reforge_tagger_clothing_thresh",
                "reforge_tagger_camera_thresh",
                "reforge_tagger_pose_thresh",
                "reforge_tagger_subgroups",
            }
            missing = required - elem_ids
            assert not missing, f"Missing Gradio 4 elem_ids: {missing}"

            # Verify zero broken dependency targets across entire compiled Gradio 4 app
            comp_ids = {c["id"] for c in cfg.get("components", [])}
            for dep in cfg.get("dependencies", []):
                for cid in list(dep.get("inputs", [])) + list(dep.get("outputs", [])):
                    assert cid in comp_ids, f"Broken Gradio dependency target {cid} in dep {dep.get('id')}"

            # Verify infotext prompt round-trip (what Send to txt2img / img2img pastes)
            parsed = infotext_utils.parse_generation_parameters("1girl, solo, long hair, blue eyes")
            assert parsed.get("Prompt") == "1girl, solo, long hair, blue eyes", parsed

            # Verify FastAPI endpoints register cleanly
            from fastapi import FastAPI
            from fastapi.testclient import TestClient

            app = FastAPI()
            mod.on_app_started(demo, app)
            client = TestClient(app)
            r = client.get("/tagger/v1/interrogators")
            assert r.status_code == 200 and len(r.json()["models"]) >= 17, r.text
            r_u = client.post("/tagger/v1/unload")
            assert r_u.status_code == 200
            r_oa = client.get("/openapi.json")
            assert r_oa.status_code == 200, r_oa.text
            oa = r_oa.json()
            assert "/tagger/v1/interrogate" in oa.get("paths", {}), oa.get("paths", {}).keys()
            assert "InterrogateRequest" in oa.get("components", {}).get("schemas", {})
            r_docs = client.get("/docs")
            assert r_docs.status_code == 200
            r_bad_b64 = client.post("/tagger/v1/interrogate", json={"image": "not-valid-image-bytes"})
            assert r_bad_b64.status_code == 400
            print(f"ok   real reForge Gradio 4 ui.create_ui() + paste buttons + REST API + OpenAPI ({len(r.json()['models'])} models)")
    finally:
        os.chdir(prev_cwd)


def main() -> int:
    test_preprocessors()
    test_vitdet_tiny_forward()
    test_pixai_v1_loader_preserves_rope()
    test_postprocess_and_merge()
    test_subgroups_and_thresholds()
    test_presets_and_batch()
    test_openai_vlm_http_client()
    test_local_pixai_v09_onnx_if_present()
    test_reforge_gradio4_ui_integration()
    print("ALL_REFORGE_TAGGER_TESTS_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
