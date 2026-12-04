import json
from pathlib import Path
from typing import cast

from ai_diffusion.backend.api import ConditioningInput
from ai_diffusion.backend.comfy_workflow import ComfyWorkflow
from ai_diffusion.backend.resources import Arch
from ai_diffusion.backend.workflow import TextPrompt, prepare_prompts
from ai_diffusion.files import FileCollection, FileLibrary
from ai_diffusion.style import Style
from ai_diffusion.bbox_prompt import (
    bbox_from_canvas_edges,
    bbox_indices_at_point,
    bbox_to_canvas_edges,
    build_prompt,
    empty_state,
    is_moss_bbox_prompt,
    normalise_state,
    parse_prompt,
)


def test_native_moss_coordinates_round_trip():
    bbox = bbox_from_canvas_edges(100, 120, 420, 520, 1024, 768)
    assert bbox == [-264, -412, 136, -92]
    assert bbox_to_canvas_edges(bbox, 1024, 768) == (100.0, 120.0, 420.0, 520.0)


def test_build_prompt_writes_native_schema_and_strips_editor_metadata():
    state = empty_state(1024, 768)
    state["summary"]["caption"] = "A quiet street"
    state["items"] = [
        {
            "label": "character",
            "caption": "woman in a red coat",
            "tags": ["woman", "red coat"],
            "bbox": [-200, -150, 200, 150],
            "locked": True,
            "visible": False,
            "include_in_prompt": True,
        },
        {
            "label": "object",
            "caption": "lamp",
            "tags": [],
            "bbox": [-100, 100, 100, 300],
            "locked": False,
            "visible": True,
            "include_in_prompt": False,
        },
    ]

    payload = build_prompt(state)
    data = json.loads(payload)

    assert data["bbox_coord_space"] == "abs_centralized"
    assert data["bbox_format"] == "yxyx"
    assert data["summary"]["caption"] == "A quiet street"
    assert len(data["items"]) == 1
    assert data["items"][0]["bbox"] == [-200, -150, 200, 150]
    assert "locked" not in data["items"][0]
    assert "visible" not in data["items"][0]


def test_prompt_parse_and_validation_round_trip():
    state = empty_state(640, 480)
    state["summary"]["caption"] = "Cafe"
    state["items"] = [
        {"label": "text", "caption": "sign", "text": "OPEN", "bbox": [-80, -100, 80, 100]}
    ]
    prompt = build_prompt(state)

    assert is_moss_bbox_prompt(prompt)
    restored = parse_prompt(prompt, 640, 480)
    assert restored is not None
    assert restored["items"][0]["text"] == "OPEN"
    assert restored["items"][0]["bbox"] == [-80, -100, 80, 100]


def test_palette_arrays_survive_prompt_round_trip_and_box_templates():
    from ai_diffusion.bbox_prompt import apply_box_template, make_box_template

    palette = ["#fa2953", "#edbe67", "#25e9f3"]
    state = empty_state(1200, 800)
    state["summary"]["caption"] = "At a beach"
    state["items"] = [
        {
            "label": "object",
            "caption": "beach sand",
            "palette": palette,
            "bbox": [370, -600, 836, 628],
        }
    ]

    prompt = build_prompt(state)
    data = json.loads(prompt)
    assert data["items"][0]["palette"] == palette

    restored = parse_prompt(prompt, 1200, 800)
    assert restored is not None
    assert restored["items"][0]["palette"] == palette

    template = make_box_template(state["items"][0], 1200, 800)
    assert template["palette"] == palette
    applied = apply_box_template(None, template, 1200, 800)
    assert applied["palette"] == palette

    # An empty palette is omitted rather than serialised as an empty field.
    restored["items"][0]["palette"] = []
    assert "palette" not in json.loads(build_prompt(restored))["items"][0]


def test_prompt_validator_rejects_non_moss_and_invalid_boxes():
    assert not is_moss_bbox_prompt("a normal text prompt")
    assert not is_moss_bbox_prompt(json.dumps({
        "summary": {"caption": "x"},
        "items": [],
        "bbox_coord_space": "top_left",
        "bbox_format": "xyxy",
    }))
    assert not is_moss_bbox_prompt(json.dumps({
        "summary": {"caption": "x"},
        "items": [{"label": "object", "caption": "x", "bbox": [1, 2, 3]}],
        "bbox_coord_space": "abs_centralized",
        "bbox_format": "yxyx",
    }))

    assert not is_moss_bbox_prompt(json.dumps({
        "summary": {"caption": "x"},
        "items": [{
            "label": "object", "caption": "x", "bbox": [1, 2, 3, 4],
            "palette": ["#fa2953", 42],
        }],
        "bbox_coord_space": "abs_centralized",
        "bbox_format": "yxyx",
    }))


def test_text_prompt_does_not_merge_style_or_translate_native_moss_json():
    prompt = json.dumps({
        "summary": {"caption": "A cat #literal __wildcard__ <lora:Example>"},
        "items": [],
        "bbox_coord_space": "abs_centralized",
        "bbox_format": "yxyx",
    }, ensure_ascii=False)

    class NoTranslation:
        def translate(self, _text: str) -> str:
            raise AssertionError("MOSS BBox JSON must not be translated")

    result = TextPrompt(prompt, "de").prepare(
        cast(ComfyWorkflow, NoTranslation()),
        style_prompt="STYLE SUFFIX",
        arch=Arch.moss,
    )
    assert result == prompt


def test_text_prompt_keeps_regular_moss_prose_path():
    class Translation:
        def translate(self, text: str) -> str:
            return f"translated:{text}"

    result = TextPrompt("a red fox", "de").prepare(
        cast(ComfyWorkflow, Translation()), style_prompt=None, arch=Arch.moss
    )
    assert result == "translated:a red fox"



def test_single_box_template_round_trip_and_relative_size(tmp_path):
    from ai_diffusion.bbox_prompt import (
        BOX_TEMPLATES_FILE,
        PRESETS_FILE,
        apply_box_template,
        load_box_templates,
        make_box_template,
        save_box_templates,
    )

    item = {
        "label": "character",
        "caption": "woman in a red coat",
        "tags": ["red coat", "smiling"],
        "bbox": [-100, -200, 200, 100],
        "include_in_prompt": False,
        "locked": True,
    }
    template = make_box_template(item, 1000, 800)
    assert "bbox" not in template
    assert template["size_ratio"] == [0.3, 0.375]
    assert "locked" not in template and "visible" not in template
    assert save_box_templates(tmp_path, {"Red coat woman": template})
    loaded = load_box_templates(tmp_path)["Red coat woman"]
    target = {
        "label": "object",
        "caption": "old",
        "tags": [],
        "bbox": [-50, -100, 50, 100],
        "visible": False,
        "locked": False,
    }
    applied = apply_box_template(target, loaded, 2000, 1600)
    assert applied["label"] == "character"
    assert applied["caption"] == "woman in a red coat"
    assert applied["tags"] == ["red coat", "smiling"]
    assert applied["include_in_prompt"] is False
    assert applied["visible"] is False
    left, top, right, bottom = bbox_to_canvas_edges(applied["bbox"], 2000, 1600)
    assert round(right - left) == 600
    assert round(bottom - top) == 600
    new_box = apply_box_template(None, loaded, 2000, 1600)
    assert new_box["locked"] is False and new_box["visible"] is True
    assert new_box["include_in_prompt"] is False
    assert (tmp_path / BOX_TEMPLATES_FILE).exists()
    assert not (tmp_path / PRESETS_FILE).exists()


def test_editor_metadata_is_preserved_but_only_prompt_exclusion_affects_export():
    state = empty_state(1024, 768)
    state["items"] = [
        {"label": "object", "caption": "visible and included", "bbox": [-80, -100, 80, 100]},
        {
            "label": "character",
            "caption": "hidden but included",
            "bbox": [-60, 120, 80, 260],
            "visible": False,
        },
        {
            "label": "text",
            "caption": "visible but excluded",
            "text": "TEST",
            "bbox": [-30, -240, 30, -180],
            "include_in_prompt": False,
            "locked": True,
        },
    ]
    normalized = normalise_state(state, 1024, 768)
    assert normalized["items"][1]["visible"] is False
    assert normalized["items"][2]["locked"] is True
    assert normalized["items"][2]["include_in_prompt"] is False
    payload = json.loads(build_prompt(normalized))
    assert [item["caption"] for item in payload["items"]] == [
        "visible and included",
        "hidden but included",
    ]
    assert all(
        not ({"visible", "locked", "include_in_prompt"} & set(item))
        for item in payload["items"]
    )


def test_grid_snapping_marquee_and_visible_hit_testing():
    from ai_diffusion.bbox_prompt import (
        bbox_indices_at_point,
        bbox_indices_intersecting_rect,
        snap_bbox_to_grid,
        snap_value,
        toggle_selection_index,
    )

    assert snap_value(39, 16) == 32
    assert snap_value(41, 16) == 48
    original = bbox_from_canvas_edges(37, 45, 237, 245, 1000, 800)
    snapped = snap_bbox_to_grid(original, 16, 1000, 800)
    assert bbox_to_canvas_edges(snapped, 1000, 800) == (32.0, 48.0, 232.0, 248.0)
    edge_box = bbox_from_canvas_edges(950, 750, 1000, 800, 1000, 800)
    edge_snapped = bbox_to_canvas_edges(
        snap_bbox_to_grid(edge_box, 64, 1000, 800), 1000, 800
    )
    assert edge_snapped == (950.0, 750.0, 1000.0, 800.0)
    items = [
        {"bbox": bbox_from_canvas_edges(10, 10, 50, 50, 100, 100)},
        {
            "bbox": bbox_from_canvas_edges(60, 60, 90, 90, 100, 100),
            "visible": False,
        },
    ]
    assert bbox_indices_intersecting_rect(items, (0, 0, 55, 55), 100, 100) == {0}
    assert bbox_indices_at_point(items, 75, 75, 100, 100) == []
    assert bbox_indices_at_point(items, 75, 75, 100, 100, visible_only=False) == [1]
    assert toggle_selection_index({0, 2}, 1) == {0, 1, 2}
    assert toggle_selection_index({0, 2}, 2) == {0}


def test_native_bbox_scales_and_moves_without_changing_format():
    from ai_diffusion.bbox_prompt import bbox_offset

    state = empty_state(2000, 1000)
    original = [-200, -800, 200, 800]
    state["items"] = [{"label": "object", "caption": "bed", "bbox": original}]
    scaled = normalise_state(state, 1000, 500)
    assert scaled["items"][0]["bbox"] == [-100, -400, 100, 400]

    moved = bbox_offset([-312, -412, 88, -12], 20, 15, 1024, 1024)
    assert moved == [-297, -392, 103, 8]
    pushed_to_edge = bbox_offset([-312, -412, 88, -12], 1000, 1000, 1024, 1024)
    assert pushed_to_edge == [112, 112, 512, 512]


def test_ui_preferences_persist_both_splitters_and_grid_options(tmp_path):
    from ai_diffusion.bbox_prompt import (
        DEFAULT_DETAIL_SASH_FRACTION,
        UI_PREFS_FILE,
        load_ui_preferences,
        save_ui_preferences,
    )

    preferences = {
        "sash_fraction": 0.71,
        "detail_sash_fraction": 0.24,
        "show_prompts": True,
        "show_grid": True,
        "snap_grid": True,
        "grid_spacing": 64,
    }
    assert save_ui_preferences(tmp_path, preferences)
    restored = load_ui_preferences(tmp_path)
    assert restored["sash_fraction"] == 0.71
    assert restored["detail_sash_fraction"] == 0.24
    assert restored["show_prompts"] is True
    assert restored["show_grid"] is True
    assert restored["snap_grid"] is True
    assert restored["grid_spacing"] == 64

    old_preferences_path = tmp_path / UI_PREFS_FILE
    old_preferences_path.write_text(
        json.dumps({"sash_fraction": 0.70, "show_prompts": True}),
        encoding="utf-8",
    )
    restored_old = load_ui_preferences(tmp_path)
    assert restored_old["detail_sash_fraction"] == DEFAULT_DETAIL_SASH_FRACTION
    assert restored_old["show_grid"] is False
    assert restored_old["snap_grid"] is False
    assert restored_old["grid_spacing"] == 32

    assert save_ui_preferences(tmp_path, {"grid_spacing": 12})
    assert load_ui_preferences(tmp_path)["grid_spacing"] == 32


def test_overlapping_box_hits_are_topmost_first_and_cycle_underneath():
    from ai_diffusion.bbox_prompt import next_bbox_under_pointer

    stack = bbox_indices_at_point(
        [
            {"bbox": [-80, -80, 80, 80]},
            {"bbox": [-40, -40, 100, 100]},
            {"bbox": [0, 0, 120, 120]},
        ],
        220,
        220,
        400,
        400,
    )
    assert stack == [2, 1, 0]
    assert next_bbox_under_pointer(stack, -1) == 2
    assert next_bbox_under_pointer(stack, 2) == 1
    assert next_bbox_under_pointer(stack, 1) == 0
    assert next_bbox_under_pointer(stack, 0) == 2


def test_uniform_group_scaling_preserves_relative_geometry_and_bounds():
    from ai_diffusion.bbox_prompt import bbox_group_bounds, uniform_scale_bbox_group

    boxes = {
        0: bbox_from_canvas_edges(10, 10, 30, 30, 100, 100),
        1: bbox_from_canvas_edges(30, 20, 50, 40, 100, 100),
    }
    assert bbox_group_bounds(list(boxes.values()), 100, 100) == (10.0, 10.0, 50.0, 40.0)
    scaled = uniform_scale_bbox_group(boxes, "se", (90, 70), 100, 100)
    edges = {i: bbox_to_canvas_edges(box, 100, 100) for i, box in scaled.items()}
    assert edges[0] == (10.0, 10.0, 50.0, 50.0)
    assert edges[1] == (50.0, 30.0, 90.0, 70.0)
    assert edges[0][0:2] == (10.0, 10.0)
    assert round(edges[0][2] - edges[0][0], 5) == round(
        edges[1][2] - edges[1][0], 5
    )

    side_scaled = uniform_scale_bbox_group(boxes, "e", (70, 25), 100, 100)
    side_edges = {
        i: bbox_to_canvas_edges(box, 100, 100) for i, box in side_scaled.items()
    }
    assert side_edges[0] == (10.0, 2.0, 40.0, 32.0)
    assert side_edges[1] == (40.0, 18.0, 70.0, 48.0)
    assert side_edges[0][2] - side_edges[0][0] == side_edges[0][3] - side_edges[0][1]

    edge_scaled = uniform_scale_bbox_group(boxes, "se", (500, 500), 100, 100)
    edge_edges = [bbox_to_canvas_edges(box, 100, 100) for box in edge_scaled.values()]
    assert max(edge[2] for edge in edge_edges) <= 100
    assert max(edge[3] for edge in edge_edges) <= 100
    assert uniform_scale_bbox_group({0: boxes[0]}, "se", (90, 90), 100, 100) == {
        0: boxes[0]
    }


def test_emoji_font_choice_and_unicode_json_round_trip():
    from ai_diffusion.bbox_prompt import choose_emoji_font_family

    assert choose_emoji_font_family(["Arial", "Segoe UI Emoji"]) == "Segoe UI Emoji"
    assert choose_emoji_font_family(["Noto Color Emoji", "Arial"]) == "Noto Color Emoji"
    assert choose_emoji_font_family(["Arial", "TkDefaultFont"]) is None

    state = empty_state(800, 600)
    state["summary"]["caption"] = "A cheerful scene ❤️ 😀"
    state["items"] = [
        {
            "label": "character",
            "caption": "café owner smiling ❤️",
            "tags": ["friendly 😀"],
            "bbox": bbox_from_canvas_edges(20, 30, 240, 280, 800, 600),
        },
        {
            "label": "text",
            "caption": "a glowing sign",
            "text": "Café ❤️ — open!",
            "bbox": bbox_from_canvas_edges(300, 40, 500, 140, 800, 600),
        },
    ]
    prompt = build_prompt(state)
    assert "❤️" in prompt and "😀" in prompt and "Café" in prompt
    restored = parse_prompt(prompt, 800, 600)
    assert restored is not None
    assert restored["summary"]["caption"] == state["summary"]["caption"]
    assert restored["items"][0]["caption"] == state["items"][0]["caption"]
    assert restored["items"][0]["tags"] == state["items"][0]["tags"]
    assert restored["items"][1]["text"] == state["items"][1]["text"]


def test_prompt_parser_rejects_malformed_bbox_coordinates():
    malformed = json.dumps({
        "summary": {"caption": "Bad"},
        "items": [{"label": "object", "caption": "bad box", "bbox": [1, 2, "x", 4]}],
        "bbox_coord_space": "abs_centralized",
        "bbox_format": "yxyx",
    })
    non_finite = json.dumps({
        "summary": {"caption": "Bad"},
        "items": [{"label": "object", "caption": "bad box", "bbox": [1, 2, float("inf"), 4]}],
        "bbox_coord_space": "abs_centralized",
        "bbox_format": "yxyx",
    })
    assert parse_prompt(malformed, 512, 512) is None
    assert parse_prompt(non_finite, 512, 512) is None



def test_prepare_prompts_preserves_bbox_json_verbatim():
    prompt = json.dumps(
        {
            "summary": {"caption": "A cat #literal __wildcard__ <lora:Example>"},
            "items": [],
            "bbox_coord_space": "abs_centralized",
            "bbox_format": "yxyx",
        },
        ensure_ascii=False,
        indent=2,
    )
    style = Style(Path("default.json"))
    style.checkpoints = []
    style.style_prompt = "SHOULD NOT BE APPENDED"
    style.negative_prompt = ""
    files = FileLibrary(FileCollection(), FileCollection())
    result = prepare_prompts(
        ConditioningInput(prompt),
        style,
        seed=123,
        arch=Arch.moss,
        files=files,
    )

    assert result.conditioning is not None
    assert result.conditioning.positive == prompt
    assert result.metadata["prompt_final"] == prompt
