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
