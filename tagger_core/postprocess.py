"""Tag filtering, category thresholding, kaomoji-safe formatting, and dual-model merging."""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Dict, List, Optional, Tuple

from tagger_core.interrogators import TagResult
from tagger_core.subgroups import SUBGROUPS, classify_general_subgroup

KAOMOJIS = {
    "0_0", "(o)_(o)", "+_+", "+_-", "._.", "<o>_<o>", "<|>_<|>", "=_=",
    ">_<", "3_3", "6_9", ">_o", "@_@", "^_^", "o_o", "u_u", "x_x",
    "|_|", "||_||", ";p", ";)", ":d", ":p", ":3", ":-)", ";-)",
}

CATEGORY_DISPLAY_ORDER = ("character", "copyright", "general", "style", "meta", "artist", "rating")


@dataclass
class FilterOptions:
    use_model_defaults: bool = True
    general_threshold: float = 0.35
    character_threshold: float = 0.85
    copyright_threshold: float = 0.25
    style_threshold: float = 0.20
    meta_threshold: float = 0.25
    rating_threshold: float = 0.45
    use_subgroup_thresholds: bool = False
    clothing_threshold: float = 0.35
    camera_threshold: float = 0.35
    pose_threshold: float = 0.35
    enabled_categories: Tuple[str, ...] = ("general", "character", "copyright", "style", "meta", "artist")
    enabled_subgroups: Tuple[str, ...] = SUBGROUPS
    include_rating_in_output: bool = False
    replace_underscore: bool = True
    escape_brackets: bool = False
    sort_mode: str = "Confidence"  # 'Confidence' | 'Category' | 'Alphabetical'
    keep_tags: str = ""
    exclude_tags: str = ""
    exclude_regex: str = ""
    search_regex: str = ""
    replace_text: str = ""
    additional_tags: str = ""
    insert_position: str = "Start"  # 'Start' | 'Middle' | 'End' | 'After position'
    insert_offset: int = 0
    max_tags: int = 0  # 0 = unlimited


@dataclass
class FormattedTagOutput:
    text: str
    tags_list: List[str]
    tag_scores: Dict[str, float]
    category_scores: Dict[str, Dict[str, float]]
    ratings: Dict[str, float]
    subgroup_scores: Dict[str, Dict[str, float]] = field(default_factory=dict)
    nl_caption: str = ""
    warning: str = ""


def _norm_key(tag: str) -> str:
    t = tag.strip().lower()
    if t in KAOMOJIS:
        return t
    return t.replace("_", " ")


def format_tag(tag: str, replace_underscore: bool = True, escape_brackets: bool = False) -> str:
    s = tag.strip()
    if replace_underscore and s.lower() not in KAOMOJIS:
        s = s.replace("_", " ")
    if escape_brackets and s.lower() not in KAOMOJIS:
        s = s.replace("\\(", "(").replace("\\)", ")")
        s = s.replace("(", "\\(").replace(")", "\\)")
    return s


def _compile_optional_regex(pattern: str, label: str) -> Tuple[Optional[re.Pattern], str]:
    pat = (pattern or "").strip()
    if not pat:
        return None, ""
    try:
        return re.compile(pat, re.IGNORECASE), ""
    except re.error as exc:
        return None, f"Invalid {label} regex ignored: {exc}"


def _threshold_for(
    result: TagResult,
    cat: str,
    raw_tag: str,
    opts: FilterOptions,
    subgroup: Optional[str] = None,
) -> float:
    if cat == "general" and subgroup is not None and opts.use_subgroup_thresholds:
        sg_map = {
            "clothing": opts.clothing_threshold,
            "camera": opts.camera_threshold,
            "pose": opts.pose_threshold,
        }
        if subgroup in sg_map:
            return float(sg_map[subgroup])
    if opts.use_model_defaults:
        if result.per_tag_thresholds and raw_tag in result.per_tag_thresholds:
            return float(result.per_tag_thresholds[raw_tag])
        if cat in result.default_thresholds:
            return float(result.default_thresholds[cat])
        if "general" in result.default_thresholds:
            return float(result.default_thresholds["general"])
    mapping = {
        "general": opts.general_threshold,
        "character": opts.character_threshold,
        "copyright": opts.copyright_threshold,
        "style": opts.style_threshold,
        "meta": opts.meta_threshold,
        "artist": opts.style_threshold,
        "rating": opts.rating_threshold,
    }
    return float(mapping.get(cat, opts.general_threshold))


def merge_tag_results(r1: TagResult, r2: TagResult, mode: str = "average") -> TagResult:
    """Merge two Booru TagResult objects category-by-category (average or max on shared tags)."""
    merged_cats: Dict[str, Dict[str, float]] = {}
    all_cats = set(r1.categories.keys()) | set(r2.categories.keys())
    for cat in all_cats:
        d1 = r1.categories.get(cat, {})
        d2 = r2.categories.get(cat, {})
        bucket: Dict[str, float] = {}
        for k in set(d1.keys()) | set(d2.keys()):
            if k in d1 and k in d2:
                bucket[k] = max(d1[k], d2[k]) if mode == "max" else (d1[k] + d2[k]) / 2.0
            else:
                bucket[k] = d1[k] if k in d1 else d2[k]
        merged_cats[cat] = bucket

    merged_defaults = dict(r1.default_thresholds)
    for k, v in r2.default_thresholds.items():
        if k in merged_defaults:
            merged_defaults[k] = (merged_defaults[k] + v) / 2.0
        else:
            merged_defaults[k] = v

    return TagResult(
        model_name=f"{r1.model_name} + {r2.model_name}",
        categories=merged_cats,
        default_thresholds=merged_defaults,
    )


def apply_filters(result: TagResult, opts: FilterOptions) -> FormattedTagOutput:
    """Filter, sort, regex-edit, and assemble final prompt text from a TagResult."""
    warnings: List[str] = []
    keep_set = {_norm_key(t) for t in opts.keep_tags.split(",") if t.strip()}
    exclude_set = {_norm_key(t) for t in opts.exclude_tags.split(",") if t.strip()}

    exclude_re, w1 = _compile_optional_regex(opts.exclude_regex, "exclude")
    if w1:
        warnings.append(w1)
    search_re, w2 = _compile_optional_regex(opts.search_regex, "search")
    if w2:
        warnings.append(w2)

    active_cats = set(opts.enabled_categories)
    active_subgroups = set(opts.enabled_subgroups)
    if opts.include_rating_in_output:
        active_cats.add("rating")
    else:
        active_cats.discard("rating")

    selected: List[Tuple[str, str, float]] = []  # (cat, raw_tag, score)
    cat_scores: Dict[str, Dict[str, float]] = {}
    subgroup_scores: Dict[str, Dict[str, float]] = {}

    for cat in CATEGORY_DISPLAY_ORDER:
        bucket = result.categories.get(cat)
        if not bucket:
            continue
        if cat not in active_cats:
            continue
        kept_bucket: Dict[str, float] = {}
        for raw_tag, score in bucket.items():
            nk = _norm_key(raw_tag)
            fmt_preview = format_tag(raw_tag, replace_underscore=opts.replace_underscore, escape_brackets=False)
            subgroup = classify_general_subgroup(raw_tag) if cat == "general" else None
            if nk in keep_set:
                selected.append((cat, raw_tag, score))
                kept_bucket[raw_tag] = score
                if subgroup is not None:
                    subgroup_scores.setdefault(subgroup, {})[raw_tag] = score
                continue
            if subgroup is not None and subgroup not in active_subgroups:
                continue
            thresh = _threshold_for(result, cat, raw_tag, opts, subgroup=subgroup)
            if score < thresh:
                continue
            if nk in exclude_set:
                continue
            if exclude_re and (exclude_re.search(raw_tag) or exclude_re.search(fmt_preview)):
                continue
            selected.append((cat, raw_tag, score))
            kept_bucket[raw_tag] = score
            if subgroup is not None:
                subgroup_scores.setdefault(subgroup, {})[raw_tag] = score
        if kept_bucket:
            cat_scores[cat] = dict(sorted(kept_bucket.items(), key=lambda kv: kv[1], reverse=True))

    subgroup_scores_sorted = {
        sg: dict(sorted(vals.items(), key=lambda kv: kv[1], reverse=True))
        for sg, vals in subgroup_scores.items()
        if vals
    }

    # Deduplicate same tag appearing in multiple categories (keep highest confidence)
    dedup: Dict[str, Tuple[str, str, float]] = {}
    for cat, raw_tag, score in selected:
        nk = _norm_key(raw_tag)
        if nk not in dedup or score > dedup[nk][2]:
            dedup[nk] = (cat, raw_tag, score)
    items = list(dedup.values())

    cat_rank = {c: i for i, c in enumerate(CATEGORY_DISPLAY_ORDER)}
    if opts.sort_mode == "Category":
        items.sort(key=lambda x: (cat_rank.get(x[0], 99), -x[2], x[1]))
    elif opts.sort_mode == "Alphabetical":
        items.sort(key=lambda x: _norm_key(x[1]))
    else:
        items.sort(key=lambda x: (-x[2], cat_rank.get(x[0], 99), x[1]))

    if opts.max_tags and opts.max_tags > 0:
        items = items[: int(opts.max_tags)]

    formatted_tags: List[str] = []
    score_map: Dict[str, float] = {}
    seen_out: set[str] = set()
    for _, raw_tag, score in items:
        s = format_tag(raw_tag, replace_underscore=opts.replace_underscore, escape_brackets=opts.escape_brackets)
        if search_re is not None:
            try:
                s = search_re.sub(opts.replace_text or "", s).strip()
            except re.error as exc:
                warnings.append(f"Replace pattern error ignored: {exc}")
        if not s:
            continue
        key = s.lower()
        if key in seen_out:
            continue
        seen_out.add(key)
        formatted_tags.append(s)
        score_map[s] = round(score, 4)

    extras = [t.strip() for t in opts.additional_tags.split(",") if t.strip()]
    extras = [t for t in extras if t.lower() not in seen_out]
    if extras:
        pos_mode = (opts.insert_position or "Start").strip()
        if pos_mode == "End":
            formatted_tags = formatted_tags + extras
        elif pos_mode == "Middle":
            mid = len(formatted_tags) // 2
            formatted_tags = formatted_tags[:mid] + extras + formatted_tags[mid:]
        elif pos_mode.startswith("After"):
            idx = max(0, min(int(opts.insert_offset or 0), len(formatted_tags)))
            formatted_tags = formatted_tags[:idx] + extras + formatted_tags[idx:]
        else:
            formatted_tags = extras + formatted_tags

    ratings_sorted = dict(sorted(result.ratings.items(), key=lambda kv: kv[1], reverse=True))
    return FormattedTagOutput(
        text=", ".join(formatted_tags),
        tags_list=formatted_tags,
        tag_scores=score_map,
        category_scores=cat_scores,
        ratings=ratings_sorted,
        subgroup_scores=subgroup_scores_sorted,
        nl_caption=result.nl_caption,
        warning="; ".join(warnings),
    )


def combine_booru_and_nl(
    booru_text: str,
    nl_caption: str,
    order: str = "Booru -> NL",
    separator: str = ", ",
) -> str:
    b = (booru_text or "").strip()
    n = (nl_caption or "").strip()
    if b and n:
        sep = "\n" if separator == "Newline" else ", "
        if order == "NL -> Booru":
            return f"{n}{sep}{b}"
        return f"{b}{sep}{n}"
    return b or n
