"""Toolkit-independent MOSS BBox prompt model and geometry helpers.

Ported from PxC PhotoCraft bbox_prompt.py. Stored coordinates remain MOSS-native
abs_centralized/yxyx throughout editing and serialization.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

# fmt: off
PRESETS_FILE = "bbox_prompt_presets.json"
BOX_TEMPLATES_FILE = "bbox_prompt_box_templates.json"
LABELS = ("object", "character", "text")
HANDLE_SIZE = 7
HANDLE_HIT_RADIUS = 13
MIN_BOX = 2
GRID_SPACINGS = (8, 16, 32, 64, 128)
TYPE_OUTLINE_COLORS = {
    "object": "#56B4E9",     # blue
    "character": "#E76F51", # vermilion / coral
    "text": "#C792EA",      # purple
}


def empty_state(width: int, height: int) -> dict:
    """An empty editor document with its source PhotoCraft dimensions."""
    return {"width": max(1, int(width)), "height": max(1, int(height)),
            "summary": {"caption": ""}, "items": []}


def _number(value):
    """MOSS examples use integer pixel coordinates; retain that representation."""
    return int(round(float(value)))


def bbox_from_canvas_edges(left: float, top: float, right: float, bottom: float,
                           width: int, height: int) -> list[int]:
    """Create a native MOSS [y1, x1, y2, x2] bbox from image-space edge points.

    This is used only when a user draws or resizes a box. The returned list is
    the editor's stored representation and the exact representation MOSS gets.
    """
    W, H = float(width), float(height)
    x1, x2 = sorted((float(left), float(right)))
    y1, y2 = sorted((float(top), float(bottom)))
    return [_number(y1 - H / 2), _number(x1 - W / 2),
            _number(y2 - H / 2), _number(x2 - W / 2)]


def bbox_to_canvas_edges(bbox, width: int, height: int) -> tuple[float, float, float, float]:
    """Map a native MOSS bbox to image-space edges for canvas display/hit testing."""
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        raise ValueError("bbox must contain four yxyx coordinates")
    y1, x1, y2, x2 = (float(v) for v in bbox)
    return x1 + width / 2, y1 + height / 2, x2 + width / 2, y2 + height / 2


def bbox_offset(bbox, dx: float, dy: float, width: int, height: int) -> list[int]:
    """Move a native MOSS bbox, keeping its size and its native coordinate order."""
    y1, x1, y2, x2 = (float(v) for v in bbox)
    box_w, box_h = x2 - x1, y2 - y1
    half_w, half_h = float(width) / 2, float(height) / 2
    new_x1 = max(-half_w, min(half_w - box_w, x1 + dx))
    new_y1 = max(-half_h, min(half_h - box_h, y1 + dy))
    return clamp_bbox([new_y1, new_x1, new_y1 + box_h, new_x1 + box_w], width, height)


def clamp_bbox(bbox, width: int, height: int) -> list[int]:
    """Clamp a native MOSS bbox to the document while keeping at least 2 px sides."""
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        raise ValueError("bbox must contain four yxyx coordinates")
    y1, x1, y2, x2 = (float(v) for v in bbox)
    W, H = float(width), float(height)
    y1 = max(-H / 2, min(H / 2 - MIN_BOX, y1))
    x1 = max(-W / 2, min(W / 2 - MIN_BOX, x1))
    y2 = max(y1 + MIN_BOX, min(H / 2, y2))
    x2 = max(x1 + MIN_BOX, min(W / 2, x2))
    return [_number(y1), _number(x1), _number(y2), _number(x2)]


def scale_bbox(bbox, old_width: int, old_height: int, width: int, height: int) -> list[int]:
    """Scale native centered pixel coordinates to a new document resolution."""
    sx, sy = float(width) / max(1, int(old_width)), float(height) / max(1, int(old_height))
    y1, x1, y2, x2 = (float(v) for v in bbox)
    return clamp_bbox([y1 * sy, x1 * sx, y2 * sy, x2 * sx], width, height)


def _normalise_item(item: dict, width: int, height: int) -> dict:
    label = str(item.get("label", "object"))
    if label not in LABELS:
        label = "object"
    bbox = item.get("bbox")
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        bbox = [-height / 8, -width / 8, height / 8, width / 8]
    bbox = clamp_bbox(bbox, width, height)
    tags = item.get("tags", [])
    if isinstance(tags, str):
        tags = [x.strip() for x in tags.split(",") if x.strip()]
    if not isinstance(tags, list):
        tags = []
    palette = item.get("palette", [])
    if isinstance(palette, str):
        palette = [palette]
    if not isinstance(palette, list):
        palette = []
    palette = [value.strip() for value in palette
               if isinstance(value, str) and value.strip()]
    out = {"label": label, "caption": str(item.get("caption", "")),
           "tags": [str(x).strip() for x in tags if str(x).strip()],
           "bbox": bbox,
           # These are editor metadata, deliberately excluded from build_prompt().
           "locked": bool(item.get("locked", False)),
           "visible": bool(item.get("visible", True)),
           "include_in_prompt": bool(item.get("include_in_prompt", True))}
    if palette:
        out["palette"] = palette
    if label == "text":
        out["text"] = str(item.get("text", ""))
    return out


def normalise_state(state: dict | None, width: int, height: int) -> dict:
    """Return safe native-MOSS editor state for the current document dimensions."""
    W, H = max(1, int(width)), max(1, int(height))
    if not isinstance(state, dict):
        return empty_state(W, H)
    old_w = max(1, int(state.get("width", W) or W))
    old_h = max(1, int(state.get("height", H) or H))
    summary = state.get("summary")
    if isinstance(summary, str):
        summary = {"caption": summary}
    if not isinstance(summary, dict):
        summary = {}
    items = []
    raw_items = state.get("items", [])
    if isinstance(raw_items, list):
        for raw in raw_items:
            if not isinstance(raw, dict):
                continue
            item = dict(raw)
            bbox = item.get("bbox")
            if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
                continue
            if (old_w, old_h) != (W, H):
                item["bbox"] = scale_bbox(bbox, old_w, old_h, W, H)
            items.append(_normalise_item(item, W, H))
    out = {"width": W, "height": H,
           "summary": {"caption": str(summary.get("caption", ""))}, "items": items}
    if state.get("background_path"):
        out["background_path"] = str(state["background_path"])
    return out


def build_prompt(state: dict, width: int | None = None, height: int | None = None) -> str:
    """Build MOSS JSON; editor-hidden/excluded/locked metadata never leaks to the workflow."""
    W = int(width or state.get("width") or 1024)
    H = int(height or state.get("height") or 1024)
    s = normalise_state(state, W, H)
    items = []
    for item in s["items"]:
        if not item.get("include_in_prompt", True):
            continue
        row = {"label": item["label"], "caption": item["caption"]}
        if item["tags"]:
            row["tags"] = list(item["tags"])
        if item.get("palette"):
            row["palette"] = list(item["palette"])
        if item["label"] == "text":
            row["text"] = item.get("text", "")
        row["bbox"] = list(item["bbox"])
        items.append(row)
    payload = {
        "summary": {"caption": s["summary"]["caption"]},
        "items": items,
        "bbox_coord_space": "abs_centralized",
        "bbox_format": "yxyx",
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def parse_prompt(prompt: str, width: int, height: int) -> dict | None:
    """Recover editor data from an existing native MOSS prompt, or return None."""
    if not is_moss_bbox_prompt(prompt):
        return None
    try:
        data = json.loads(prompt)
        return normalise_state(data, width, height)
    except (TypeError, ValueError, OverflowError):
        return None


def load_presets(config_dir: str | Path) -> dict:
    path = Path(config_dir) / PRESETS_FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {str(k): v for k, v in data.items() if isinstance(k, str) and isinstance(v, dict)} if isinstance(data, dict) else {}


def save_presets(config_dir: str | Path, presets: dict) -> bool:
    path = Path(config_dir) / PRESETS_FILE
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(presets, ensure_ascii=False, indent=2), encoding="utf-8")
        return True
    except (OSError, TypeError, ValueError):
        return False


def load_box_templates(config_dir: str | Path) -> dict:
    """Load named single-BBox templates, separate from whole-editor presets."""
    path = Path(config_dir) / BOX_TEMPLATES_FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {str(k): v for k, v in data.items() if isinstance(k, str) and isinstance(v, dict)}


def save_box_templates(config_dir: str | Path, templates: dict) -> bool:
    """Persist named per-box templates independently of the editor's full-scene presets."""
    path = Path(config_dir) / BOX_TEMPLATES_FILE
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(templates, ensure_ascii=False, indent=2), encoding="utf-8")
        return True
    except (OSError, TypeError, ValueError):
        return False


def make_box_template(item: dict, width: int, height: int) -> dict:
    """Store one box's editable content and relative size, never its absolute canvas position."""
    clean = _normalise_item(item, width, height)
    left, top, right, bottom = bbox_to_canvas_edges(clean["bbox"], width, height)
    result = {"label": clean["label"], "caption": clean["caption"], "tags": list(clean["tags"]),
              "size_ratio": [max(0.01, (right - left) / width), max(0.01, (bottom - top) / height)],
              "include_in_prompt": clean["include_in_prompt"]}
    if clean.get("palette"):
        result["palette"] = list(clean["palette"])
    if clean["label"] == "text":
        result["text"] = clean.get("text", "")
    return result


def apply_box_template(item: dict | None, template: dict, width: int, height: int,
                       center: tuple[float, float] | None = None) -> dict:
    """Apply template contents and relative size to a box, preserving its center by default."""
    source = _normalise_item(template, width, height)
    if item is None:
        cx, cy = center or (width / 2, height / 2)
    else:
        left, top, right, bottom = bbox_to_canvas_edges(item["bbox"], width, height)
        cx, cy = (left + right) / 2, (top + bottom) / 2
    ratio = template.get("size_ratio", [0.2, 0.2])
    try:
        rw, rh = float(ratio[0]), float(ratio[1])
    except (TypeError, ValueError, IndexError):
        rw, rh = 0.2, 0.2
    box_w = max(MIN_BOX, min(width, rw * width))
    box_h = max(MIN_BOX, min(height, rh * height))
    bbox = bbox_from_canvas_edges(cx - box_w / 2, cy - box_h / 2,
                                  cx + box_w / 2, cy + box_h / 2, width, height)
    return {"label": source["label"], "caption": source["caption"], "tags": list(source["tags"]),
            "bbox": bbox, "locked": False if item is None else bool(item.get("locked", False)),
            "visible": True if item is None else bool(item.get("visible", True)),
            "include_in_prompt": bool(template.get("include_in_prompt", True)),
            **({"palette": list(source["palette"])} if source.get("palette") else {}),
            **({"text": source.get("text", "")} if source["label"] == "text" else {})}


def snap_value(value: float, spacing: int) -> float:
    """Snap one document-space coordinate to the nearest grid line."""
    step = max(1, int(spacing))
    return float(round(float(value) / step) * step)


def snap_bbox_to_grid(bbox, spacing: int, width: int, height: int) -> list[int]:
    """Snap a box's top-left anchor while preserving its size and staying inside the document."""
    left, top, _right, _bottom = bbox_to_canvas_edges(bbox, width, height)
    new_left, new_top = snap_value(left, spacing), snap_value(top, spacing)
    # bbox_offset clamps to the canvas without shrinking the box. At a non-grid-aligned
    # image edge, keeping the whole box inside takes precedence over exact grid alignment.
    return bbox_offset(bbox, new_left - left, new_top - top, width, height)


def box_intersects_rect(bbox, rect, width: int, height: int) -> bool:
    """Whether a native MOSS BBox intersects an image-space marquee rectangle."""
    left, top, right, bottom = bbox_to_canvas_edges(bbox, width, height)
    x1, y1, x2, y2 = rect
    return not (right < x1 or left > x2 or bottom < y1 or top > y2)


def bbox_indices_intersecting_rect(items: list[dict], rect, width: int, height: int) -> set[int]:
    """Return visible boxes intersecting an image-space marquee rectangle."""
    return {i for i, item in enumerate(items)
            if item.get("visible", True) and box_intersects_rect(item["bbox"], rect, width, height)}


def toggle_selection_index(indices: set[int], index: int) -> set[int]:
    """Return a copy of a multi-selection with one index toggled."""
    updated = set(indices)
    if index in updated:
        updated.remove(index)
    else:
        updated.add(index)
    return updated


UI_PREFS_FILE = "bbox_prompt_ui.json"
DEFAULT_SASH_FRACTION = 0.65
DEFAULT_DETAIL_SASH_FRACTION = 0.27  # upper BBox list share; Selected box gets the larger lower pane


def load_ui_preferences(config_dir: str | Path) -> dict:
    """Load non-document editor preferences such as splitter position."""
    path = Path(config_dir) / UI_PREFS_FILE
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    try:
        fraction = float(data.get("sash_fraction", DEFAULT_SASH_FRACTION))
    except (TypeError, ValueError):
        fraction = DEFAULT_SASH_FRACTION
    try:
        detail_fraction = float(data.get("detail_sash_fraction", DEFAULT_DETAIL_SASH_FRACTION))
    except (TypeError, ValueError):
        detail_fraction = DEFAULT_DETAIL_SASH_FRACTION
    try:
        grid_spacing = int(data.get("grid_spacing", 32))
    except (TypeError, ValueError):
        grid_spacing = 32
    if grid_spacing not in GRID_SPACINGS:
        grid_spacing = 32
    return {
        "sash_fraction": max(0.30, min(0.82, fraction)),
        "detail_sash_fraction": max(0.18, min(0.65, detail_fraction)),
        "show_prompts": bool(data.get("show_prompts", False)),
        "show_grid": bool(data.get("show_grid", False)),
        "snap_grid": bool(data.get("snap_grid", False)),
        "grid_spacing": grid_spacing,
    }


def save_ui_preferences(config_dir: str | Path, preferences: dict) -> bool:
    path = Path(config_dir) / UI_PREFS_FILE
    try:
        fraction = float(preferences.get("sash_fraction", DEFAULT_SASH_FRACTION))
        detail_fraction = float(preferences.get("detail_sash_fraction", DEFAULT_DETAIL_SASH_FRACTION))
        payload = {
            "sash_fraction": max(0.30, min(0.82, fraction)),
            "detail_sash_fraction": max(0.18, min(0.65, detail_fraction)),
            "show_prompts": bool(preferences.get("show_prompts", False)),
            "show_grid": bool(preferences.get("show_grid", False)),
            "snap_grid": bool(preferences.get("snap_grid", False)),
            "grid_spacing": int(preferences.get("grid_spacing", 32)),
        }
        if payload["grid_spacing"] not in GRID_SPACINGS:
            payload["grid_spacing"] = 32
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return True
    except (OSError, TypeError, ValueError):
        return False


def bbox_indices_at_point(items: list[dict], x: float, y: float,
                          width: int, height: int, visible_only: bool = True) -> list[int]:
    """Return all hit boxes, topmost first (reverse paint order)."""
    matches = []
    for index in range(len(items) - 1, -1, -1):
        if visible_only and not items[index].get("visible", True):
            continue
        left, top, right, bottom = bbox_to_canvas_edges(items[index]["bbox"], width, height)
        if left <= x <= right and top <= y <= bottom:
            matches.append(index)
    return matches


def next_bbox_under_pointer(indices: list[int], current_index: int) -> int:
    """Select the next box beneath the current selection, wrapping at the bottom."""
    if not indices:
        return -1
    if current_index not in indices:
        return indices[0]
    return indices[(indices.index(current_index) + 1) % len(indices)]


def bbox_group_bounds(bboxes, width: int, height: int) -> tuple[float, float, float, float] | None:
    """Return the image-space union rectangle of a collection of native MOSS boxes."""
    edges = [bbox_to_canvas_edges(bbox, width, height) for bbox in bboxes]
    if not edges:
        return None
    return (min(edge[0] for edge in edges), min(edge[1] for edge in edges),
            max(edge[2] for edge in edges), max(edge[3] for edge in edges))


def uniform_scale_bbox_group(bboxes: dict[int, list[int]], handle: str, pointer: tuple[float, float],
                             width: int, height: int) -> dict[int, list[int]]:
    """Uniformly scale a group of native MOSS boxes from a shared resize handle.

    The opposite corner is the anchor for corner handles; the opposite edge's
    midpoint is the anchor for side handles. Every box receives the same scale
    factor, preserving relative positions, sizes and aspect ratios. Grid snapping
    is intentionally not applied per box because doing so would distort the group.
    """
    if len(bboxes) < 2 or handle not in {"nw", "n", "ne", "e", "se", "s", "sw", "w"}:
        return {int(i): list(bbox) for i, bbox in bboxes.items()}
    edges = {int(i): bbox_to_canvas_edges(bbox, width, height) for i, bbox in bboxes.items()}
    bounds = bbox_group_bounds(list(bboxes.values()), width, height)
    if bounds is None:
        return {int(i): list(bbox) for i, bbox in bboxes.items()}
    left, top, right, bottom = bounds
    group_w, group_h = right - left, bottom - top
    if group_w < MIN_BOX or group_h < MIN_BOX:
        return {int(i): list(bbox) for i, bbox in bboxes.items()}

    px, py = float(pointer[0]), float(pointer[1])
    if handle in ("nw", "ne", "sw", "se"):
        ax = right if "w" in handle else left
        ay = bottom if "n" in handle else top
        moving_x = left if "w" in handle else right
        moving_y = top if "n" in handle else bottom
        vx, vy = moving_x - ax, moving_y - ay
        denominator = vx * vx + vy * vy
        factor = ((px - ax) * vx + (py - ay) * vy) / denominator if denominator else 1.0
    elif handle == "e":
        ax, ay = left, (top + bottom) / 2
        factor = (px - ax) / group_w
    elif handle == "w":
        ax, ay = right, (top + bottom) / 2
        factor = (ax - px) / group_w
    elif handle == "s":
        ax, ay = (left + right) / 2, top
        factor = (py - ay) / group_h
    else:  # north: anchor at the bottom midpoint
        ax, ay = (left + right) / 2, bottom
        factor = (ay - py) / group_h

    min_factor = 0.0
    for box_left, box_top, box_right, box_bottom in edges.values():
        min_factor = max(min_factor, MIN_BOX / max(MIN_BOX, box_right - box_left),
                         MIN_BOX / max(MIN_BOX, box_bottom - box_top))
    max_factor = float("inf")
    for low, high, anchor, limit in ((left, right, ax, float(width)),
                                     (top, bottom, ay, float(height))):
        if low < anchor - 1e-9:
            max_factor = min(max_factor, anchor / (anchor - low))
        if high > anchor + 1e-9:
            max_factor = min(max_factor, (limit - anchor) / (high - anchor))
    if max_factor < min_factor:
        return {int(i): list(bbox) for i, bbox in bboxes.items()}
    factor = max(min_factor, min(max_factor, factor))

    result = {}
    for index, (box_left, box_top, box_right, box_bottom) in edges.items():
        scaled = (ax + (box_left - ax) * factor, ay + (box_top - ay) * factor,
                  ax + (box_right - ax) * factor, ay + (box_bottom - ay) * factor)
        result[index] = bbox_from_canvas_edges(*scaled, width, height)
    return result


def word_delete_count(text: str, backwards: bool = True) -> int:
    """Number of characters Ctrl+Backspace/Delete removes, including adjacent whitespace.

    A word is treated as a non-whitespace run. This makes punctuation and emoji
    sequences part of the token being deleted instead of leaving stray symbols.
    """
    value = str(text or "")
    if not value:
        return 0
    if backwards:
        index = len(value) - 1
        while index >= 0 and value[index].isspace():
            index -= 1
        while index >= 0 and not value[index].isspace():
            index -= 1
        return len(value) - index - 1
    index = 0
    while index < len(value) and value[index].isspace():
        index += 1
    while index < len(value) and not value[index].isspace():
        index += 1
    return index


def choose_emoji_font_family(families) -> str | None:
    """Choose an installed emoji-capable font for text fields, without requiring one on every OS."""
    available = {str(name).casefold(): str(name) for name in families}
    for candidate in ("Segoe UI Emoji", "Apple Color Emoji", "Noto Color Emoji",
                      "Noto Emoji", "Segoe UI Symbol", "Symbola"):
        if candidate.casefold() in available:
            return available[candidate.casefold()]
    return None


def type_outline_color(label: str) -> str:
    """High-contrast, type-specific BBox outline color for the dark canvas."""
    return TYPE_OUTLINE_COLORS.get(str(label), TYPE_OUTLINE_COLORS["object"])


def resize_cursor(handle: str) -> str:
    """Return a Tk cursor shape that signals the handle's resize direction."""
    return {
        "nw": "top_left_corner", "se": "bottom_right_corner",
        "ne": "top_right_corner", "sw": "bottom_left_corner",
        "n": "sb_v_double_arrow", "s": "sb_v_double_arrow",
        "e": "sb_h_double_arrow", "w": "sb_h_double_arrow",
    }.get(handle, "sizing")


def is_moss_bbox_prompt(prompt: str) -> bool:
    """Return True only for a structurally valid MOSS BBox JSON prompt.

    This validates without re-serializing: callers can pass the original string
    byte-for-byte to the encoder after a successful check.
    """
    try:
        data = json.loads(prompt)
    except (TypeError, ValueError):
        return False
    if not isinstance(data, dict):
        return False
    if data.get("bbox_coord_space") != "abs_centralized" or data.get("bbox_format") != "yxyx":
        return False
    summary = data.get("summary")
    items = data.get("items")
    if not isinstance(summary, dict) or not isinstance(summary.get("caption", ""), str):
        return False
    if not isinstance(items, list):
        return False
    for item in items:
        if not isinstance(item, dict):
            return False
        if item.get("label") not in LABELS or not isinstance(item.get("caption", ""), str):
            return False
        bbox = item.get("bbox")
        if not isinstance(bbox, list) or len(bbox) != 4:
            return False
        try:
            coordinates = [float(value) for value in bbox]
            if not all(math.isfinite(value) for value in coordinates):
                return False
        except (TypeError, ValueError, OverflowError):
            return False
        if "tags" in item and not isinstance(item["tags"], list):
            return False
        if "palette" in item and (
            not isinstance(item["palette"], list)
            or not all(isinstance(value, str) for value in item["palette"])
        ):
            return False
        if item.get("label") == "text" and not isinstance(item.get("text", ""), str):
            return False
    return True


