"""reForge Gradio 4 UI tab and REST API for sd-webui-reforge-tagger."""

from __future__ import annotations

import base64
import io
from pathlib import Path
import sys
import time
from typing import Dict, List, Optional, Tuple

import gradio as gr
from PIL import Image

EXT_ROOT = Path(__file__).resolve().parent.parent
if str(EXT_ROOT) not in sys.path:
    sys.path.insert(0, str(EXT_ROOT))

from tagger_core.batch import run_batch
from tagger_core.interrogators import (
    MANAGER,
    TagResult,
    available_devices,
    call_openai_vlm,
    free_vram,
)
from tagger_core.postprocess import (
    CATEGORY_DISPLAY_ORDER,
    FilterOptions,
    apply_filters,
    combine_booru_and_nl,
    merge_tag_results,
)
from tagger_core import presets as preset_store
from tagger_core.subgroups import SUBGROUPS

NL_VLM_KEY = "__openai_vlm__"
DEFAULT_MODEL_1 = "wd-eva02-tagger-2026-canary"
DEFAULT_CATEGORIES = ["general", "character", "copyright", "style", "meta", "artist"]
SUBGROUP_CHOICES = [("Clothing", "clothing"), ("Camera Angle", "camera"), ("Pose", "pose")]
DEFAULT_SUBGROUPS = list(SUBGROUPS)

PRESET_FIELD_KEYS = [
    "model1",
    "model2",
    "merge_mode",
    "combine_order",
    "combine_sep",
    "device",
    "precision",
    "unload_after",
    "use_model_defaults",
    "general_threshold",
    "character_threshold",
    "copyright_threshold",
    "style_threshold",
    "meta_threshold",
    "rating_threshold",
    "use_subgroup_thresholds",
    "clothing_threshold",
    "camera_threshold",
    "pose_threshold",
    "enabled_categories",
    "enabled_subgroups",
    "include_rating",
    "replace_underscore",
    "escape_brackets",
    "sort_mode",
    "max_tags",
    "keep_tags",
    "exclude_tags",
    "exclude_regex",
    "search_regex",
    "replace_text",
    "additional_tags",
    "insert_position",
    "insert_offset",
    "vlm_url",
    "vlm_model",
    "vlm_inject_booru",
    "vlm_system_prompt",
    "vlm_user_prompt",
    "vlm_temperature",
    "vlm_max_tokens",
]


def _default_thresholds_for_model(model_key: str) -> Tuple[float, float, float, float, float, float, float, float, float]:
    """Return (general, character, copyright, style, meta, rating, clothing, camera, pose) defaults."""
    itr = MANAGER.registry.get(model_key)
    defs = dict(itr.default_thresholds) if itr is not None else {}
    g = float(defs.get("general", 0.35))
    c = float(defs.get("character", 0.85))
    cp = float(defs.get("copyright", 0.25))
    st = float(defs.get("style", defs.get("artist", 0.20)))
    mt = float(defs.get("meta", 0.25))
    rt = float(defs.get("rating", 0.45))
    return (g, c, cp, st, mt, rt, g, g, g)


def _model1_choices() -> List[Tuple[str, str]]:
    return MANAGER.list_choices()


def _model2_choices() -> List[Tuple[str, str]]:
    return [("None", "None"), ("OpenAI-Compatible VLM (HTTP)", NL_VLM_KEY)] + MANAGER.list_choices()


def _format_category_markdown(
    cat_scores: Dict[str, Dict[str, float]],
    subgroup_scores: Optional[Dict[str, Dict[str, float]]] = None,
    nl_caption: str = "",
) -> str:
    lines: List[str] = []
    for cat in CATEGORY_DISPLAY_ORDER:
        bucket = cat_scores.get(cat)
        if not bucket:
            continue
        items = ", ".join(f"`{k}` ({v:.2f})" for k, v in list(bucket.items())[:40])
        suffix = f" ... (+{len(bucket) - 40} more)" if len(bucket) > 40 else ""
        lines.append(f"**{cat.capitalize()} ({len(bucket)}):** {items}{suffix}")
    if subgroup_scores:
        sg_labels = {"clothing": "Clothing (sub-group)", "camera": "Camera Angle (sub-group)", "pose": "Pose (sub-group)"}
        for sg in SUBGROUPS:
            bucket = subgroup_scores.get(sg)
            if not bucket:
                continue
            items = ", ".join(f"`{k}` ({v:.2f})" for k, v in list(bucket.items())[:30])
            suffix = f" ... (+{len(bucket) - 30} more)" if len(bucket) > 30 else ""
            lines.append(f"**{sg_labels[sg]} ({len(bucket)}):** {items}{suffix}")
    if nl_caption:
        lines.append(f"**Natural Language Caption:** {nl_caption}")
    return "\n\n".join(lines) if lines else "_No tags above threshold._"


def _build_filter_options(
    use_model_defaults: bool,
    general_threshold: float,
    character_threshold: float,
    copyright_threshold: float,
    style_threshold: float,
    meta_threshold: float,
    rating_threshold: float,
    use_subgroup_thresholds: bool,
    clothing_threshold: float,
    camera_threshold: float,
    pose_threshold: float,
    enabled_categories: List[str],
    enabled_subgroups: List[str],
    include_rating: bool,
    replace_underscore: bool,
    escape_brackets: bool,
    sort_mode: str,
    max_tags: int,
    keep_tags: str,
    exclude_tags: str,
    exclude_regex: str,
    search_regex: str,
    replace_text: str,
    additional_tags: str,
    insert_position: str,
    insert_offset: int,
) -> FilterOptions:
    return FilterOptions(
        use_model_defaults=bool(use_model_defaults),
        general_threshold=float(general_threshold),
        character_threshold=float(character_threshold),
        copyright_threshold=float(copyright_threshold),
        style_threshold=float(style_threshold),
        meta_threshold=float(meta_threshold),
        rating_threshold=float(rating_threshold),
        use_subgroup_thresholds=bool(use_subgroup_thresholds),
        clothing_threshold=float(clothing_threshold),
        camera_threshold=float(camera_threshold),
        pose_threshold=float(pose_threshold),
        enabled_categories=tuple(enabled_categories or ()),
        enabled_subgroups=tuple(enabled_subgroups or ()),
        include_rating_in_output=bool(include_rating),
        replace_underscore=bool(replace_underscore),
        escape_brackets=bool(escape_brackets),
        sort_mode=str(sort_mode or "Confidence"),
        max_tags=int(max_tags or 0),
        keep_tags=str(keep_tags or ""),
        exclude_tags=str(exclude_tags or ""),
        exclude_regex=str(exclude_regex or ""),
        search_regex=str(search_regex or ""),
        replace_text=str(replace_text or ""),
        additional_tags=str(additional_tags or ""),
        insert_position=str(insert_position or "Start"),
        insert_offset=int(insert_offset or 0),
    )


def interrogate_pil(
    image: Image.Image,
    model1_key: str,
    model2_key: str,
    merge_mode: str,
    combine_order: str,
    combine_sep: str,
    device_choice: str,
    precision: str,
    unload_after: bool,
    filter_opts: FilterOptions,
    vlm_url: str = "",
    vlm_model: str = "",
    vlm_api_key: str = "",
    vlm_inject_booru: bool = True,
    vlm_system_prompt: str = "",
    vlm_user_prompt: str = "",
    vlm_temperature: float = 0.7,
    vlm_max_tokens: int = 512,
) -> Tuple[str, List[str], Dict[str, float], Dict[str, float], Dict[str, Dict[str, float]], Dict[str, Dict[str, float]], str, str]:
    """Run Model 1 (+ optional Model 2 Booru merge or HTTP VLM) and return formatted outputs."""
    t0 = time.perf_counter()
    try:
        itr1 = MANAGER.get(model1_key)
        res1: TagResult = itr1.interrogate(image, device_choice=device_choice, precision=precision)
        combined_res = res1
        nl_caption = ""

        if model2_key and model2_key != "None" and model2_key != NL_VLM_KEY and model2_key != model1_key:
            itr2 = MANAGER.get(model2_key)
            res2 = itr2.interrogate(image, device_choice=device_choice, precision=precision)
            combined_res = merge_tag_results(res1, res2, mode="max" if merge_mode == "Max" else "average")

        formatted = apply_filters(combined_res, filter_opts)

        if model2_key == NL_VLM_KEY:
            booru_ctx = formatted.text if vlm_inject_booru else ""
            nl_caption = call_openai_vlm(
                image=image,
                endpoint_url=vlm_url,
                model_name=vlm_model,
                api_key=vlm_api_key,
                system_prompt=vlm_system_prompt,
                user_prompt=vlm_user_prompt,
                temperature=vlm_temperature,
                max_tokens=vlm_max_tokens,
                booru_tags_context=booru_ctx,
            )
            final_text = combine_booru_and_nl(
                formatted.text,
                nl_caption,
                order=combine_order,
                separator=combine_sep,
            )
        else:
            final_text = formatted.text

        dt = time.perf_counter() - t0
        status = f"Tagged with {combined_res.model_name} in {dt:.2f}s ({len(formatted.tags_list)} tags)."
        if nl_caption:
            status += " + VLM caption."
        if formatted.warning:
            status += f" Warning: {formatted.warning}"
        return (
            final_text,
            formatted.tags_list,
            formatted.ratings,
            formatted.tag_scores,
            formatted.category_scores,
            formatted.subgroup_scores,
            nl_caption,
            status,
        )
    finally:
        if unload_after:
            MANAGER.unload_all()


def on_ui_tabs():
    m1_choices = _model1_choices()
    m2_choices = _model2_choices()
    default_m1 = DEFAULT_MODEL_1 if any(k == DEFAULT_MODEL_1 for _, k in m1_choices) else (m1_choices[0][1] if m1_choices else "")
    dev_choices = available_devices()
    init_g, init_c, init_cp, init_st, init_mt, init_rt, init_cloth, init_cam, init_pose = _default_thresholds_for_model(default_m1)

    with gr.Blocks(analytics_enabled=False) as tagger_tab:
        with gr.Row(equal_height=False, elem_id="reforge_tagger_root"):
            with gr.Column(scale=5, min_width=360):
                with gr.Tabs(elem_id="reforge_tagger_mode_tabs"):
                    with gr.TabItem("Single Image"):
                        input_image = gr.Image(
                            label="Source Image",
                            type="pil",
                            sources=["upload", "clipboard"],
                            elem_id="reforge_tagger_input_image",
                        )
                        with gr.Row(equal_height=False):
                            btn_tag = gr.Button("Tag Image", variant="primary", elem_id="reforge_tagger_run_btn")
                            btn_clear = gr.Button("Clear", elem_id="reforge_tagger_clear_btn")
                            auto_tag = gr.Checkbox(
                                label="Auto-tag on upload",
                                value=False,
                                elem_id="reforge_tagger_auto_tag",
                            )

                    with gr.TabItem("Batch Directory"):
                        batch_input_dir = gr.Textbox(
                            label="Input directory",
                            placeholder="/path/to/images",
                            elem_id="reforge_tagger_batch_in",
                        )
                        batch_output_dir = gr.Textbox(
                            label="Output directory (blank = same as input)",
                            placeholder="Optional output directory",
                            elem_id="reforge_tagger_batch_out",
                        )
                        with gr.Row(equal_height=False):
                            batch_ext = gr.Textbox(label="Caption extension", value=".txt", scale=1)
                            batch_existing = gr.Dropdown(
                                label="Existing captions",
                                choices=["Skip", "Overwrite", "Append", "Prepend"],
                                value="Skip",
                                scale=2,
                            )
                            batch_recursive = gr.Checkbox(label="Recursive", value=False, scale=1)
                        btn_batch = gr.Button("Run Batch Tagging", variant="primary", elem_id="reforge_tagger_batch_btn")

                with gr.Group(elem_id="reforge_tagger_model_box"):
                    with gr.Row(equal_height=False):
                        model1_dd = gr.Dropdown(
                            label="Model 1 (Primary Tagger)",
                            choices=m1_choices,
                            value=default_m1,
                            scale=4,
                            elem_id="reforge_tagger_model1",
                        )
                        btn_refresh_models = gr.Button("Refresh", scale=1, elem_id="reforge_tagger_refresh_btn")
                        btn_unload = gr.Button("Unload VRAM", scale=1, elem_id="reforge_tagger_unload_btn")

                    with gr.Row(equal_height=False):
                        model2_dd = gr.Dropdown(
                            label="Model 2 (Optional merge or VLM)",
                            choices=m2_choices,
                            value="None",
                            scale=3,
                            elem_id="reforge_tagger_model2",
                        )
                        merge_mode_dd = gr.Dropdown(
                            label="Booru merge",
                            choices=["Average", "Max"],
                            value="Average",
                            scale=1,
                        )

                    with gr.Row(equal_height=False):
                        device_dd = gr.Dropdown(label="Device", choices=dev_choices, value="Auto", scale=2)
                        precision_dd = gr.Dropdown(label="Precision", choices=["Auto", "BF16", "FP16", "FP32"], value="Auto", scale=1)
                        unload_after_cb = gr.Checkbox(
                            label="Unload after tagging",
                            value=True,
                            scale=2,
                            elem_id="reforge_tagger_unload_after",
                        )

                with gr.Accordion("Thresholds & Categories", open=True, elem_id="reforge_tagger_thresh_acc"):
                    with gr.Row(equal_height=False):
                        use_model_defaults_cb = gr.Checkbox(
                            label="Use model recommended thresholds (auto-fills on model switch)",
                            value=True,
                            scale=3,
                            elem_id="reforge_tagger_use_defaults",
                        )
                        btn_reset_thresh = gr.Button(
                            "Reset Defaults",
                            scale=1,
                            elem_id="reforge_tagger_reset_thresh",
                        )
                    with gr.Row(equal_height=False):
                        general_thresh = gr.Slider(0.0, 1.0, value=init_g, step=0.01, label="General", elem_id="reforge_tagger_general_thresh")
                        character_thresh = gr.Slider(0.0, 1.0, value=init_c, step=0.01, label="Character", elem_id="reforge_tagger_character_thresh")
                        copyright_thresh = gr.Slider(0.0, 1.0, value=init_cp, step=0.01, label="Copyright / Series", elem_id="reforge_tagger_copyright_thresh")
                    with gr.Row(equal_height=False):
                        style_thresh = gr.Slider(0.0, 1.0, value=init_st, step=0.01, label="Style / Artist", elem_id="reforge_tagger_style_thresh")
                        meta_thresh = gr.Slider(0.0, 1.0, value=init_mt, step=0.01, label="Meta", elem_id="reforge_tagger_meta_thresh")
                        rating_thresh = gr.Slider(0.0, 1.0, value=init_rt, step=0.01, label="Rating", elem_id="reforge_tagger_rating_thresh")
                    with gr.Row(equal_height=False):
                        use_subgroup_thresh_cb = gr.Checkbox(
                            label="Custom sub-group thresholds (Clothing / Camera Angle / Pose; inherits General when off)",
                            value=False,
                            elem_id="reforge_tagger_use_subgroup_thresh",
                        )
                    with gr.Row(equal_height=False):
                        clothing_thresh = gr.Slider(0.0, 1.0, value=init_cloth, step=0.01, label="Clothing", elem_id="reforge_tagger_clothing_thresh")
                        camera_thresh = gr.Slider(0.0, 1.0, value=init_cam, step=0.01, label="Camera Angle", elem_id="reforge_tagger_camera_thresh")
                        pose_thresh = gr.Slider(0.0, 1.0, value=init_pose, step=0.01, label="Pose", elem_id="reforge_tagger_pose_thresh")
                    enabled_cats = gr.CheckboxGroup(
                        label="Categories to include",
                        choices=DEFAULT_CATEGORIES,
                        value=DEFAULT_CATEGORIES,
                        elem_id="reforge_tagger_categories",
                    )
                    enabled_subgroups = gr.CheckboxGroup(
                        label="General sub-groups to include (uncheck to strip all matching tags)",
                        choices=SUBGROUP_CHOICES,
                        value=DEFAULT_SUBGROUPS,
                        elem_id="reforge_tagger_subgroups",
                    )
                    with gr.Row(equal_height=False):
                        include_rating_cb = gr.Checkbox(label="Include rating tag in prompt", value=False)
                        max_tags_num = gr.Number(label="Max tags (0 = unlimited)", value=0, precision=0, minimum=0)

                with gr.Accordion("Formatting & Filters", open=False, elem_id="reforge_tagger_filter_acc"):
                    with gr.Row(equal_height=False):
                        replace_underscore_cb = gr.Checkbox(label="Replace _ with space (kaomoji-safe)", value=True)
                        escape_brackets_cb = gr.Checkbox(label="Escape (brackets)", value=False)
                        sort_mode_dd = gr.Dropdown(label="Sort order", choices=["Confidence", "Category", "Alphabetical"], value="Confidence")
                    keep_tags_tb = gr.Textbox(label="Keep tags (always keep if detected)", placeholder="1girl, solo")
                    exclude_tags_tb = gr.Textbox(label="Exclude tags (comma-separated)", placeholder="watermark, signature")
                    exclude_regex_tb = gr.Textbox(label="Exclude regex", placeholder=".*_background$")
                    with gr.Row(equal_height=False):
                        search_regex_tb = gr.Textbox(label="Search regex", placeholder="")
                        replace_text_tb = gr.Textbox(label="Replace with", placeholder="")
                    with gr.Row(equal_height=False):
                        additional_tags_tb = gr.Textbox(label="Additional tags", placeholder="masterpiece, best quality", scale=3)
                        insert_pos_dd = gr.Dropdown(
                            label="Insert position",
                            choices=["Start", "Middle", "End", "After position"],
                            value="Start",
                            scale=2,
                        )
                        insert_offset_num = gr.Number(label="Offset", value=0, precision=0, minimum=0, scale=1)

                with gr.Accordion("Natural Language VLM (Optional HTTP Endpoint)", open=False, elem_id="reforge_tagger_vlm_acc"):
                    gr.Markdown(
                        "Connect to any local or remote OpenAI-compatible VLM (`llama-server`, `vLLM`, `Ollama`, `LM Studio`) "
                        "by selecting **OpenAI-Compatible VLM (HTTP)** as Model 2. Requires zero extra packages."
                    )
                    with gr.Row(equal_height=False):
                        vlm_url_tb = gr.Textbox(label="Endpoint URL", value="http://127.0.0.1:8199/v1", scale=3)
                        vlm_model_tb = gr.Textbox(label="Model name (optional)", value="", scale=2)
                        vlm_apikey_tb = gr.Textbox(label="API key (optional)", value="", type="password", scale=2)
                    with gr.Row(equal_height=False):
                        combine_order_dd = gr.Dropdown(label="Combine order", choices=["Booru -> NL", "NL -> Booru"], value="Booru -> NL")
                        combine_sep_dd = gr.Dropdown(label="Separator", choices=["Comma", "Newline"], value="Comma")
                        vlm_inject_cb = gr.Checkbox(label="Pass Model 1 tags to VLM prompt", value=True)
                    vlm_sys_tb = gr.Textbox(label="System prompt (optional)", lines=2, value="")
                    vlm_user_tb = gr.Textbox(
                        label="User prompt",
                        lines=3,
                        value="Write a concise, accurate natural-language description of this image.",
                    )
                    with gr.Row(equal_height=False):
                        vlm_temp_sl = gr.Slider(0.0, 2.0, value=0.7, step=0.05, label="Temperature")
                        vlm_maxtok_num = gr.Number(label="Max tokens", value=512, precision=0, minimum=16, maximum=4096)

                with gr.Accordion("Presets", open=False, elem_id="reforge_tagger_presets_acc"):
                    with gr.Row(equal_height=False):
                        preset_dd = gr.Dropdown(label="Saved presets", choices=preset_store.list_presets(), value=None, scale=3)
                        btn_preset_load = gr.Button("Load", scale=1)
                        btn_preset_del = gr.Button("Delete", scale=1)
                    with gr.Row(equal_height=False):
                        preset_name_tb = gr.Textbox(label="Preset name", placeholder="e.g. pixai-anime", scale=3)
                        btn_preset_save = gr.Button("Save Preset", scale=1)

            with gr.Column(scale=5, min_width=360):
                with gr.Row(equal_height=False, elem_id="reforge_tagger_send_row"):
                    btn_send_t2i = gr.Button("Send to txt2img", elem_id="reforge_tagger_send_t2i")
                    btn_send_i2i = gr.Button("Send to img2img", elem_id="reforge_tagger_send_i2i")
                    btn_send_i2i_tags = gr.Button("Send tags to img2img", elem_id="reforge_tagger_send_i2i_tags")
                    btn_send_inpaint = gr.Button("Send to inpaint", elem_id="reforge_tagger_send_inpaint")

                output_tags = gr.Textbox(
                    label="Output Tags / Prompt (editable before sending)",
                    lines=6,
                    interactive=True,
                    show_copy_button=True,
                    elem_id="reforge_tagger_output_tags",
                )
                status_md = gr.Markdown(value="_Ready. Select a model and click Tag Image._", elem_id="reforge_tagger_status")
                rating_label = gr.Label(label="Rating", num_top_classes=4, elem_id="reforge_tagger_ratings")
                tags_label = gr.Label(label="Detected Tags (Top 30)", num_top_classes=30, elem_id="reforge_tagger_top_tags")
                with gr.Accordion("Per-Category Breakdown & Batch Report", open=False, elem_id="reforge_tagger_breakdown_acc"):
                    breakdown_md = gr.Markdown(value="_Run tagging to inspect per-category confidences._")

        # Wire native reForge Send-to-tab buttons via infotext_utils
        try:
            from modules.infotext_utils import ParamBinding, register_paste_params_button

            register_paste_params_button(
                ParamBinding(
                    paste_button=btn_send_t2i,
                    tabname="txt2img",
                    source_text_component=output_tags,
                    source_image_component=None,
                )
            )
            register_paste_params_button(
                ParamBinding(
                    paste_button=btn_send_i2i,
                    tabname="img2img",
                    source_text_component=output_tags,
                    source_image_component=input_image,
                )
            )
            register_paste_params_button(
                ParamBinding(
                    paste_button=btn_send_i2i_tags,
                    tabname="img2img",
                    source_text_component=output_tags,
                    source_image_component=None,
                )
            )
            register_paste_params_button(
                ParamBinding(
                    paste_button=btn_send_inpaint,
                    tabname="inpaint",
                    source_text_component=output_tags,
                    source_image_component=input_image,
                )
            )
        except Exception as exc:
            print(f"[reForge Tagger] Warning: could not bind paste buttons: {exc}")

        common_inputs = [
            model1_dd,
            model2_dd,
            merge_mode_dd,
            combine_order_dd,
            combine_sep_dd,
            device_dd,
            precision_dd,
            unload_after_cb,
            use_model_defaults_cb,
            general_thresh,
            character_thresh,
            copyright_thresh,
            style_thresh,
            meta_thresh,
            rating_thresh,
            use_subgroup_thresh_cb,
            clothing_thresh,
            camera_thresh,
            pose_thresh,
            enabled_cats,
            enabled_subgroups,
            include_rating_cb,
            replace_underscore_cb,
            escape_brackets_cb,
            sort_mode_dd,
            max_tags_num,
            keep_tags_tb,
            exclude_tags_tb,
            exclude_regex_tb,
            search_regex_tb,
            replace_text_tb,
            additional_tags_tb,
            insert_pos_dd,
            insert_offset_num,
            vlm_url_tb,
            vlm_model_tb,
            vlm_apikey_tb,
            vlm_inject_cb,
            vlm_sys_tb,
            vlm_user_tb,
            vlm_temp_sl,
            vlm_maxtok_num,
        ]

        preset_components = [
            model1_dd,
            model2_dd,
            merge_mode_dd,
            combine_order_dd,
            combine_sep_dd,
            device_dd,
            precision_dd,
            unload_after_cb,
            use_model_defaults_cb,
            general_thresh,
            character_thresh,
            copyright_thresh,
            style_thresh,
            meta_thresh,
            rating_thresh,
            use_subgroup_thresh_cb,
            clothing_thresh,
            camera_thresh,
            pose_thresh,
            enabled_cats,
            enabled_subgroups,
            include_rating_cb,
            replace_underscore_cb,
            escape_brackets_cb,
            sort_mode_dd,
            max_tags_num,
            keep_tags_tb,
            exclude_tags_tb,
            exclude_regex_tb,
            search_regex_tb,
            replace_text_tb,
            additional_tags_tb,
            insert_pos_dd,
            insert_offset_num,
            vlm_url_tb,
            vlm_model_tb,
            vlm_inject_cb,
            vlm_sys_tb,
            vlm_user_tb,
            vlm_temp_sl,
            vlm_maxtok_num,
        ]

        def _run_single(image, *args):
            if image is None:
                return "", "_Please upload or paste an image first._", None, None, "_No image provided._"
            (
                m1, m2, merge_mode, comb_order, comb_sep, dev, prec, unload_after,
                use_defs, g_t, c_t, cp_t, st_t, mt_t, r_t,
                use_sg, cl_t, cam_t, pos_t, cats, subgs, inc_r,
                rep_u, esc_b, sort_m, max_t, keep_t, exc_t, exc_re, srch_re, repl_t, add_t, ins_pos, ins_off,
                v_url, v_mod, v_key, v_inj, v_sys, v_usr, v_tmp, v_mtok,
            ) = args
            fopts = _build_filter_options(
                use_defs, g_t, c_t, cp_t, st_t, mt_t, r_t,
                use_sg, cl_t, cam_t, pos_t, cats, subgs, inc_r,
                rep_u, esc_b, sort_m, max_t, keep_t, exc_t, exc_re, srch_re, repl_t, add_t, ins_pos, ins_off,
            )
            try:
                text, _, ratings, scores, cat_scores, sg_scores, nl_cap, status = interrogate_pil(
                    image=image,
                    model1_key=m1,
                    model2_key=m2,
                    merge_mode=merge_mode,
                    combine_order=comb_order,
                    combine_sep=comb_sep,
                    device_choice=dev,
                    precision=prec,
                    unload_after=bool(unload_after),
                    filter_opts=fopts,
                    vlm_url=v_url,
                    vlm_model=v_mod,
                    vlm_api_key=v_key,
                    vlm_inject_booru=bool(v_inj),
                    vlm_system_prompt=v_sys,
                    vlm_user_prompt=v_usr,
                    vlm_temperature=float(v_tmp),
                    vlm_max_tokens=int(v_mtok),
                )
                top_scores = dict(list(scores.items())[:30]) if scores else None
                return (
                    text,
                    status,
                    ratings or None,
                    top_scores,
                    _format_category_markdown(cat_scores, sg_scores, nl_cap),
                )
            except Exception as exc:
                return "", f"**Error:** {exc}", None, None, f"**Error:** `{exc}`"

        def _auto_tag_handler(image, enabled, *args):
            if not enabled or image is None:
                return gr.update(), gr.update(), gr.update(), gr.update(), gr.update()
            return _run_single(image, *args)

        def _clear_handler():
            return None, "", "_Cleared._", None, None, "_Cleared._"

        def _refresh_models_handler(cur_m1, cur_m2):
            MANAGER.refresh()
            c1 = _model1_choices()
            c2 = _model2_choices()
            v1 = cur_m1 if any(k == cur_m1 for _, k in c1) else (c1[0][1] if c1 else None)
            v2 = cur_m2 if any(k == cur_m2 for _, k in c2) else "None"
            return (
                gr.update(choices=c1, value=v1),
                gr.update(choices=c2, value=v2),
                f"Refreshed model list ({len(c1)} taggers available).",
            )

        def _unload_handler():
            unloaded = MANAGER.unload_all()
            if unloaded:
                return f"Unloaded from memory/VRAM: {', '.join(unloaded)}."
            free_vram()
            return "No tagger models were loaded (VRAM cache flushed)."

        def _run_batch_handler(in_dir, out_dir, ext, existing_mode, recursive, *args, progress=gr.Progress()):
            if not (in_dir or "").strip():
                return "", "**Error:** Please enter an input directory.", None, None, "_Missing input directory._"
            (
                m1, m2, merge_mode, comb_order, comb_sep, dev, prec, unload_after,
                use_defs, g_t, c_t, cp_t, st_t, mt_t, r_t,
                use_sg, cl_t, cam_t, pos_t, cats, subgs, inc_r,
                rep_u, esc_b, sort_m, max_t, keep_t, exc_t, exc_re, srch_re, repl_t, add_t, ins_pos, ins_off,
                v_url, v_mod, v_key, v_inj, v_sys, v_usr, v_tmp, v_mtok,
            ) = args
            fopts = _build_filter_options(
                use_defs, g_t, c_t, cp_t, st_t, mt_t, r_t,
                use_sg, cl_t, cam_t, pos_t, cats, subgs, inc_r,
                rep_u, esc_b, sort_m, max_t, keep_t, exc_t, exc_re, srch_re, repl_t, add_t, ins_pos, ins_off,
            )
            t0 = time.perf_counter()

            def _tag_one(im: Image.Image):
                text, tags_list, _, _, _, _, _, _ = interrogate_pil(
                    image=im,
                    model1_key=m1,
                    model2_key=m2,
                    merge_mode=merge_mode,
                    combine_order=comb_order,
                    combine_sep=comb_sep,
                    device_choice=dev,
                    precision=prec,
                    unload_after=False,  # keep loaded across the batch, unload once at end
                    filter_opts=fopts,
                    vlm_url=v_url,
                    vlm_model=v_mod,
                    vlm_api_key=v_key,
                    vlm_inject_booru=bool(v_inj),
                    vlm_system_prompt=v_sys,
                    vlm_user_prompt=v_usr,
                    vlm_temperature=float(v_tmp),
                    vlm_max_tokens=int(v_mtok),
                )
                return text, tags_list

            def _prog(i: int, total: int, rel: str):
                progress((i, max(total, 1)), desc=f"Tagging {i}/{total}: {rel}")

            try:
                summary = run_batch(
                    input_dir=in_dir,
                    output_dir=out_dir,
                    output_ext=ext,
                    recursive=bool(recursive),
                    existing_mode=existing_mode,
                    tag_fn=_tag_one,
                    progress_cb=_prog,
                )
            except Exception as exc:
                return "", f"**Batch Error:** {exc}", None, None, f"**Error:** `{exc}`"
            finally:
                if unload_after:
                    MANAGER.unload_all()

            dt = time.perf_counter() - t0
            status = (
                f"Batch finished in {dt:.2f}s: **{summary.processed}** tagged, "
                f"**{summary.skipped}** skipped, **{summary.failed}** failed."
            )
            top_freq = None
            if summary.tag_counts and summary.processed > 0:
                top_freq = {k: round(v / summary.processed, 4) for k, v in list(summary.tag_counts.items())[:30]}
            lines = [status]
            if summary.tag_counts:
                freq_str = ", ".join(f"`{k}` ({v})" for k, v in list(summary.tag_counts.items())[:50])
                lines.append(f"**Most frequent tags:** {freq_str}")
            if summary.errors:
                err_str = "\n".join(f"- `{e}`" for e in summary.errors[:20])
                lines.append(f"**Errors ({len(summary.errors)}):**\n{err_str}")
            return ", ".join(list(summary.tag_counts.keys())[:30]), status, None, top_freq, "\n\n".join(lines)

        def _save_preset_handler(name, *vals):
            try:
                data = dict(zip(PRESET_FIELD_KEYS, vals))
                saved_name, choices = preset_store.save_preset(name, data)
                return gr.update(choices=choices, value=saved_name), f"Saved preset `{saved_name}`."
            except Exception as exc:
                return gr.update(), f"**Preset error:** {exc}"

        def _load_preset_handler(name):
            data = preset_store.load_preset(name)
            if not data:
                return [gr.update()] * len(PRESET_FIELD_KEYS) + [f"Preset `{name}` not found."]
            updates = [gr.update(value=data[k]) if k in data else gr.update() for k in PRESET_FIELD_KEYS]
            return updates + [f"Loaded preset `{name}`."]

        def _delete_preset_handler(name):
            ok, choices = preset_store.delete_preset(name)
            msg = f"Deleted preset `{name}`." if ok else f"Preset `{name}` not found."
            return gr.update(choices=choices, value=None), msg

        def _sync_model_defaults(m1_key, use_defs):
            if not use_defs:
                return [gr.update()] * 10
            g, c, cp, st, mt, rt, cl, cam, pos = _default_thresholds_for_model(m1_key)
            return [g, c, cp, st, mt, rt, False, cl, cam, pos]

        def _reset_defaults_handler(m1_key):
            g, c, cp, st, mt, rt, cl, cam, pos = _default_thresholds_for_model(m1_key)
            return [True, g, c, cp, st, mt, rt, False, cl, cam, pos, f"Reset thresholds to recommended defaults for `{m1_key}`."]

        thresh_sync_outputs = [
            general_thresh,
            character_thresh,
            copyright_thresh,
            style_thresh,
            meta_thresh,
            rating_thresh,
            use_subgroup_thresh_cb,
            clothing_thresh,
            camera_thresh,
            pose_thresh,
        ]

        model1_dd.input(
            fn=_sync_model_defaults,
            inputs=[model1_dd, use_model_defaults_cb],
            outputs=thresh_sync_outputs,
        )
        btn_reset_thresh.click(
            fn=_reset_defaults_handler,
            inputs=[model1_dd],
            outputs=[use_model_defaults_cb] + thresh_sync_outputs + [status_md],
        )
        for sl in (general_thresh, character_thresh, copyright_thresh, style_thresh, meta_thresh, rating_thresh):
            sl.input(fn=lambda: False, inputs=[], outputs=[use_model_defaults_cb])
        for sg_sl in (clothing_thresh, camera_thresh, pose_thresh):
            sg_sl.input(fn=lambda: True, inputs=[], outputs=[use_subgroup_thresh_cb])

        tag_outputs = [output_tags, status_md, rating_label, tags_label, breakdown_md]

        btn_tag.click(fn=_run_single, inputs=[input_image] + common_inputs, outputs=tag_outputs)
        input_image.upload(fn=_auto_tag_handler, inputs=[input_image, auto_tag] + common_inputs, outputs=tag_outputs)
        btn_clear.click(fn=_clear_handler, inputs=[], outputs=[input_image] + tag_outputs)
        btn_refresh_models.click(
            fn=_refresh_models_handler,
            inputs=[model1_dd, model2_dd],
            outputs=[model1_dd, model2_dd, status_md],
        )
        btn_unload.click(fn=_unload_handler, inputs=[], outputs=[status_md])
        btn_batch.click(
            fn=_run_batch_handler,
            inputs=[batch_input_dir, batch_output_dir, batch_ext, batch_existing, batch_recursive] + common_inputs,
            outputs=tag_outputs,
        )
        btn_preset_save.click(
            fn=_save_preset_handler,
            inputs=[preset_name_tb] + preset_components,
            outputs=[preset_dd, status_md],
        )
        btn_preset_load.click(
            fn=_load_preset_handler,
            inputs=[preset_dd],
            outputs=preset_components + [status_md],
        )
        btn_preset_del.click(
            fn=_delete_preset_handler,
            inputs=[preset_dd],
            outputs=[preset_dd, status_md],
        )

    return [(tagger_tab, "Tagger", "reforge_tagger_tab")]


def on_app_started(_demo, app):
    """Register lightweight REST API endpoints under /tagger/v1/*."""
    from fastapi import HTTPException
    from pydantic import BaseModel

    class InterrogateRequest(BaseModel):
        image: str
        model: str = DEFAULT_MODEL_1
        model2: str = "None"
        merge_mode: str = "Average"
        device: str = "Auto"
        precision: str = "Auto"
        unload_after: bool = True
        use_model_defaults: bool = True
        threshold: float = 0.35
        character_threshold: float = 0.85
        copyright_threshold: float = 0.25
        style_threshold: float = 0.20
        meta_threshold: float = 0.25
        rating_threshold: float = 0.45
        use_subgroup_thresholds: bool = False
        clothing_threshold: Optional[float] = None
        camera_threshold: Optional[float] = None
        pose_threshold: Optional[float] = None
        enabled_subgroups: List[str] = list(SUBGROUPS)
        replace_underscore: bool = True
        escape_brackets: bool = False
        include_rating: bool = False
        keep_tags: str = ""
        exclude_tags: str = ""
        additional_tags: str = ""

    @app.get("/tagger/v1/interrogators")
    def api_list_interrogators():
        MANAGER.refresh()
        return {
            "models": [
                {
                    "key": k,
                    "name": v.display_name,
                    "backend": v.backend_label,
                    "loaded": v.is_loaded,
                    "default_thresholds": v.default_thresholds,
                }
                for k, v in MANAGER.registry.items()
            ],
            "devices": available_devices(),
        }

    @app.post("/tagger/v1/interrogate")
    def api_interrogate(req: InterrogateRequest):
        try:
            raw = base64.b64decode(req.image.split(",", 1)[-1])
            im = Image.open(io.BytesIO(raw))
            im.load()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid base64 image: {exc}") from exc

        use_sg = bool(
            req.use_subgroup_thresholds
            or req.clothing_threshold is not None
            or req.camera_threshold is not None
            or req.pose_threshold is not None
        )
        fopts = FilterOptions(
            use_model_defaults=req.use_model_defaults,
            general_threshold=req.threshold,
            character_threshold=req.character_threshold,
            copyright_threshold=req.copyright_threshold,
            style_threshold=req.style_threshold,
            meta_threshold=req.meta_threshold,
            rating_threshold=req.rating_threshold,
            use_subgroup_thresholds=use_sg,
            clothing_threshold=req.threshold if req.clothing_threshold is None else req.clothing_threshold,
            camera_threshold=req.threshold if req.camera_threshold is None else req.camera_threshold,
            pose_threshold=req.threshold if req.pose_threshold is None else req.pose_threshold,
            enabled_subgroups=tuple(req.enabled_subgroups),
            include_rating_in_output=req.include_rating,
            replace_underscore=req.replace_underscore,
            escape_brackets=req.escape_brackets,
            keep_tags=req.keep_tags,
            exclude_tags=req.exclude_tags,
            additional_tags=req.additional_tags,
        )
        try:
            text, tags_list, ratings, scores, cat_scores, sg_scores, nl_cap, status = interrogate_pil(
                image=im,
                model1_key=req.model,
                model2_key=req.model2,
                merge_mode=req.merge_mode,
                combine_order="Booru -> NL",
                combine_sep="Comma",
                device_choice=req.device,
                precision=req.precision,
                unload_after=req.unload_after,
                filter_opts=fopts,
            )
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

        return {
            "caption": text,
            "tags": tags_list,
            "scores": scores,
            "categories": cat_scores,
            "subgroups": sg_scores,
            "ratings": ratings,
            "nl_caption": nl_cap,
            "status": status,
        }

    @app.post("/tagger/v1/unload")
    def api_unload():
        unloaded = MANAGER.unload_all()
        return {"unloaded": unloaded}


try:
    from modules import script_callbacks

    script_callbacks.on_ui_tabs(on_ui_tabs)
    script_callbacks.on_app_started(on_app_started)
except Exception:
    pass
