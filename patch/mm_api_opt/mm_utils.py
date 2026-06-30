#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#

from __future__ import annotations


def normalize_local_mm_paths(value) -> dict[str, list[str | None]] | None:
    if not isinstance(value, dict):
        return None
    image_paths = value.get("image")
    if not isinstance(image_paths, list):
        return None
    return {"image": [path if isinstance(path, str) else None for path in image_paths]}


def normalize_image_source_metadata(value) -> dict[str, list[dict | None]] | None:
    if not isinstance(value, dict):
        return None
    image_items = value.get("image")
    if not isinstance(image_items, list):
        return None

    normalized: list[dict | None] = []
    has_entry = False
    for item in image_items:
        entry = _image_source_entry_from_item(item)
        if any(value is not None for value in entry.values()):
            has_entry = True
            normalized.append(entry)
        else:
            normalized.append(None)
    if not has_entry:
        return None
    return {"image": normalized}


def extract_local_mm_paths_from_mm_data(mm_data) -> dict[str, list[str | None]] | None:
    if not isinstance(mm_data, dict):
        return None
    image_items = mm_data.get("image")
    if not isinstance(image_items, list):
        return None

    paths: list[str | None] = []
    has_local = False
    for item in image_items:
        path = getattr(item, "_ascend_mm_api_opt_local_path", None)
        if path is None:
            path = getattr(item, "_phase2_local_path", None)
        if isinstance(path, str):
            has_local = True
            paths.append(path)
        else:
            paths.append(None)
    if not has_local:
        return None
    return {"image": paths}


def extract_image_source_metadata_from_mm_data(mm_data) -> dict[str, list[dict | None]] | None:
    if not isinstance(mm_data, dict):
        return None
    image_items = mm_data.get("image")
    if not isinstance(image_items, list):
        return None

    entries: list[dict | None] = []
    has_entry = False
    for item in image_items:
        entry = {
            "media_mode": _first_attr(item, "_ascend_mm_api_opt_media_mode", "_phase2_media_mode"),
            "local_path": _first_attr(item, "_ascend_mm_api_opt_local_path", "_phase2_local_path"),
            "media_uuid": _first_attr(item, "_ascend_mm_api_opt_media_uuid", "_phase2_media_uuid"),
            "request_scope_key": _first_attr(
                item,
                "_ascend_mm_api_opt_request_scope_key",
                "_phase2_request_scope_key",
            ),
            "source_key": _first_attr(item, "_ascend_mm_api_opt_source_key", "_phase2_source_key"),
            "image_url": _first_attr(item, "_ascend_mm_api_opt_image_url", "_phase2_image_url"),
        }
        if any(isinstance(value, str) for value in entry.values()):
            has_entry = True
            entries.append(entry)
        else:
            entries.append(None)
    if not has_entry:
        return None
    return {"image": entries}


def get_image_count_from_mm_data(mm_data) -> int:
    if not isinstance(mm_data, dict):
        return 0
    image_items = mm_data.get("image")
    if not isinstance(image_items, list):
        return 0
    return len(image_items)


def are_all_image_paths_local(local_mm_paths, *, expected_count: int | None = None) -> bool:
    normalized = normalize_local_mm_paths(local_mm_paths)
    if normalized is None:
        return False
    image_paths = normalized["image"]
    if expected_count is not None and len(image_paths) != expected_count:
        return False
    if not image_paths:
        return False
    return all(isinstance(path, str) for path in image_paths)


def request_uses_local_media(mm_data) -> bool:
    image_count = get_image_count_from_mm_data(mm_data)
    if image_count <= 0:
        return False
    return are_all_image_paths_local(
        extract_local_mm_paths_from_mm_data(mm_data),
        expected_count=image_count,
    )


def _first_attr(obj, *names: str):
    for name in names:
        value = getattr(obj, name, None)
        if isinstance(value, str):
            return value
    return None


def _image_source_entry_from_item(item) -> dict[str, str | None]:
    if isinstance(item, dict):
        return {
            "media_mode": _str_or_none(item.get("media_mode")),
            "local_path": _str_or_none(item.get("local_path")),
            "media_uuid": _str_or_none(item.get("media_uuid")),
            "request_scope_key": _str_or_none(item.get("request_scope_key")),
            "source_key": _str_or_none(item.get("source_key")),
            "image_url": _str_or_none(item.get("image_url")),
        }
    return {
        "media_mode": _first_attr(item, "_ascend_mm_api_opt_media_mode", "_phase2_media_mode"),
        "local_path": _first_attr(item, "_ascend_mm_api_opt_local_path", "_phase2_local_path"),
        "media_uuid": _first_attr(item, "_ascend_mm_api_opt_media_uuid", "_phase2_media_uuid"),
        "request_scope_key": _first_attr(
            item,
            "_ascend_mm_api_opt_request_scope_key",
            "_phase2_request_scope_key",
        ),
        "source_key": _first_attr(item, "_ascend_mm_api_opt_source_key", "_phase2_source_key"),
        "image_url": _first_attr(item, "_ascend_mm_api_opt_image_url", "_phase2_image_url"),
    }


def _str_or_none(value) -> str | None:
    return str(value) if isinstance(value, str) else None



def extract_phase3_image_refs(mm_data) -> list[object] | None:
    if not isinstance(mm_data, dict):
        return None
    image_items = mm_data.get("image")
    if not isinstance(image_items, list) or not image_items:
        return None

    refs: list[object] = []
    for item in image_items:
        width = _first_attr(item, "_ascend_mm_api_opt_phase3_width", "_phase3_width")
        height = _first_attr(item, "_ascend_mm_api_opt_phase3_height", "_phase3_height")
        if width is None:
            width = getattr(item, "_ascend_mm_api_opt_phase3_width", None)
        if height is None:
            height = getattr(item, "_ascend_mm_api_opt_phase3_height", None)
        if not isinstance(width, int) or not isinstance(height, int):
            return None
        refs.append(item)
    return refs


def build_phase3_mm_data(renderer, mm_data, mm_processor_kwargs):
    refs = extract_phase3_image_refs(mm_data)
    if not refs:
        return None

    try:
        import torch

        mm_kwargs = dict(mm_processor_kwargs or {})
        mm_processor = renderer.get_mm_processor()
        info = mm_processor.info
        image_processor, patch_size = _get_phase3_grid_processor_info(
            renderer,
            info,
            mm_kwargs,
        )

        grid_rows: list[list[int]] = []
        vision_info_cache = {}
        for ref in refs:
            image_width = int(getattr(ref, "_ascend_mm_api_opt_phase3_width", None) or getattr(ref, "_phase3_width"))
            image_height = int(getattr(ref, "_ascend_mm_api_opt_phase3_height", None) or getattr(ref, "_phase3_height"))
            size_key = (image_width, image_height)
            preprocessed_size = vision_info_cache.get(size_key)
            if preprocessed_size is None:
                preprocessed_size, _ = info._get_vision_info(
                    image_width=image_width,
                    image_height=image_height,
                    num_frames=1,
                    image_processor=image_processor,
                    mm_kwargs=mm_kwargs,
                )
                vision_info_cache[size_key] = preprocessed_size
            grid_rows.append(
                [
                    1,
                    int(preprocessed_size.height) // patch_size,
                    int(preprocessed_size.width) // patch_size,
                ]
            )

        return {
            "image": {
                "image_grid_thw": torch.tensor(grid_rows, dtype=torch.int64),
            }
        }
    except Exception:
        return None


def _get_phase3_grid_processor_info(renderer, info, mm_kwargs: dict):
    cache = getattr(renderer, "_ascend_mm_api_opt_phase3_grid_processor_cache", None)
    if not isinstance(cache, dict):
        cache = {}
        setattr(renderer, "_ascend_mm_api_opt_phase3_grid_processor_cache", cache)
    try:
        cache_key = repr(sorted(mm_kwargs.items(), key=lambda item: str(item[0])))
    except Exception:
        cache_key = repr(mm_kwargs)

    cached = cache.get(cache_key)
    if cached is not None:
        return cached

    image_processor = info.get_image_processor(**mm_kwargs)
    patch_size = int(info.get_hf_config().vision_config.patch_size)
    cached = (image_processor, patch_size)
    cache[cache_key] = cached
    return cached


def extract_image_paths_for_request(req_state) -> list[str | None]:
    sampling_params = getattr(req_state, "sampling_params", None)
    extra_args = getattr(sampling_params, "extra_args", None)
    if not isinstance(extra_args, dict):
        return []

    local_mm_paths = normalize_local_mm_paths(extra_args.get("phase2_local_mm_paths"))
    if local_mm_paths is None:
        return []

    image_paths = local_mm_paths["image"]
    out: list[str | None] = []
    image_idx = 0
    for feature in getattr(req_state, "mm_features", []) or []:
        if getattr(feature, "modality", None) != "image":
            continue
        out.append(image_paths[image_idx] if image_idx < len(image_paths) else None)
        image_idx += 1
    return out


def phase3_request_uses_local_media_for_req_state(req_state) -> bool:
    sampling_params = getattr(req_state, "sampling_params", None)
    extra_args = getattr(sampling_params, "extra_args", None)
    return isinstance(extra_args, dict) and bool(extra_args.get("phase3_local_mm_ready"))


def estimate_item_size(mm_item) -> int:
    import math

    if mm_item is None:
        return 1
    grid = mm_item.get("image_grid_thw") if hasattr(mm_item, "get") else None
    if hasattr(grid, "data"):
        grid = grid.data
    if hasattr(grid, "detach"):
        grid = grid.detach().cpu().tolist()
    if isinstance(grid, list) and grid and isinstance(grid[0], list):
        grid = grid[0]
    if isinstance(grid, list) and len(grid) == 3:
        return int(math.prod(int(v) for v in grid))

    pixel_values = mm_item.get("pixel_values") if hasattr(mm_item, "get") else None
    if hasattr(pixel_values, "data"):
        pixel_values = pixel_values.data
    if hasattr(pixel_values, "shape") and len(pixel_values.shape) > 0:
        return int(pixel_values.shape[0])
    return 1
