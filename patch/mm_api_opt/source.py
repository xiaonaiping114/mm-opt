#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#

from __future__ import annotations

import hashlib
import uuid
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import unquote, urlparse

_LOCAL_IMAGE_INFO_CACHE_MAX = 4096
_LOCAL_IMAGE_INFO_CACHE: OrderedDict[str, tuple[int, int, int | None, int | None]] = OrderedDict()


@dataclass
class LocalImageStub:
    path: str
    size: tuple[int, int]
    mode: str = "RGB"


def stable_local_file_uuid(filepath: Path) -> uuid.UUID:
    resolved, mtime_ns, size, _, _ = local_image_file_info(filepath)
    return stable_local_file_uuid_from_info(resolved, mtime_ns, size)


def stable_local_file_uuid_from_info(
    resolved_path: str,
    mtime_ns: int,
    size: int,
) -> uuid.UUID:
    identity = f"{resolved_path}|{mtime_ns}|{size}"
    digest = hashlib.md5(identity.encode("utf-8")).hexdigest()
    return uuid.UUID(digest)


def stable_source_uuid(prefix: str, identity: str | None) -> str | None:
    if not identity:
        return None
    digest = hashlib.sha1(identity.encode("utf-8")).hexdigest()
    return f"mm-api-opt-{prefix}-{digest}"


def local_path_from_url(url: str | None) -> Path | None:
    if not isinstance(url, str) or not url:
        return None

    parsed = urlparse(url)
    if parsed.scheme == "file":
        path = Path(unquote(parsed.path))
    elif parsed.scheme == "":
        path = Path(url)
    else:
        return None

    try:
        if not path.exists() or not path.is_file():
            return None
        return path
    except OSError:
        return None


def local_image_file_info(filepath: Path) -> tuple[str, int, int, int | None, int | None]:
    resolved = str(filepath.resolve())
    stat = filepath.stat()
    cached = _LOCAL_IMAGE_INFO_CACHE.get(resolved)
    if cached is not None:
        cached_mtime_ns, cached_size, width, height = cached
        if cached_mtime_ns == stat.st_mtime_ns and cached_size == stat.st_size:
            _LOCAL_IMAGE_INFO_CACHE.move_to_end(resolved)
            return resolved, cached_mtime_ns, cached_size, width, height

    width, height = _probe_image_size(filepath)
    _LOCAL_IMAGE_INFO_CACHE[resolved] = (stat.st_mtime_ns, stat.st_size, width, height)
    if len(_LOCAL_IMAGE_INFO_CACHE) > _LOCAL_IMAGE_INFO_CACHE_MAX:
        _LOCAL_IMAGE_INFO_CACHE.popitem(last=False)
    return resolved, stat.st_mtime_ns, stat.st_size, width, height


def local_image_stub(filepath: Path) -> LocalImageStub | None:
    resolved, _, _, width, height = local_image_file_info(filepath)
    if width is None or height is None:
        return None
    return LocalImageStub(path=resolved, size=(width, height))


def canonical_http_url(url: str | None) -> str | None:
    if not isinstance(url, str) or not url:
        return None
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"}:
        return None
    return parsed._replace(fragment="").geturl()


def is_base64_image_url(url: str | None) -> bool:
    if not isinstance(url, str):
        return False
    parsed = urlparse(url)
    if parsed.scheme != "data":
        return False
    lowered = url.lower()
    return lowered.startswith("data:image/") and ";base64," in lowered


def _get_request_scope(parser) -> str:
    request_scope = getattr(parser, "_ascend_mm_api_opt_request_scope", None)
    if not isinstance(request_scope, str):
        request_scope = uuid.uuid4().hex
        setattr(parser, "_ascend_mm_api_opt_request_scope", request_scope)
    return request_scope


def _next_media_index(parser, modality: str) -> int:
    counters = getattr(parser, "_ascend_mm_api_opt_media_indices", None)
    if not isinstance(counters, dict):
        counters = {}
        setattr(parser, "_ascend_mm_api_opt_media_indices", counters)
    next_index = int(counters.get(modality, 0))
    counters[modality] = next_index + 1
    return next_index


def resolve_image_source_info(
    parser,
    image_url: str | None,
    uuid_str: str | None,
) -> dict[str, str | None]:
    user_uuid = str(uuid_str) if uuid_str is not None else None

    local_path = local_path_from_url(image_url)
    if local_path is not None:
        resolved, mtime_ns, size, width, height = local_image_file_info(local_path)
        source_key = f"local_path:{resolved}|{mtime_ns}|{size}"
        return {
            "image_url": image_url,
            "local_path": resolved,
            "media_mode": "local_path",
            "media_uuid": user_uuid or str(stable_local_file_uuid_from_info(resolved, mtime_ns, size)),
            "request_scope_key": None,
            "source_key": source_key,
            "width": str(width) if width is not None else None,
            "height": str(height) if height is not None else None,
        }

    http_url = canonical_http_url(image_url)
    if http_url is not None:
        source_key = f"http:{http_url}"
        return {
            "image_url": image_url,
            "local_path": None,
            "media_mode": "http",
            "media_uuid": user_uuid or stable_source_uuid("http", source_key),
            "request_scope_key": None,
            "source_key": source_key,
        }

    if is_base64_image_url(image_url):
        request_scope = _get_request_scope(parser)
        image_idx = _next_media_index(parser, "image")
        source_key = f"base64:req:{request_scope}:image:{image_idx}"
        return {
            "image_url": image_url,
            "local_path": None,
            "media_mode": "base64",
            "media_uuid": user_uuid or source_key,
            "request_scope_key": f"req:{request_scope}",
            "source_key": source_key,
        }

    raw_value = image_url if isinstance(image_url, str) else None
    source_key = f"raw:{raw_value}" if raw_value else None
    return {
        "image_url": image_url,
        "local_path": None,
        "media_mode": "unknown",
        "media_uuid": user_uuid or stable_source_uuid("raw", source_key),
        "request_scope_key": _get_request_scope(parser),
        "source_key": source_key,
    }


def attach_source_metadata(media, source_info: dict[str, str | None] | None):
    if media is None or not isinstance(source_info, dict):
        return media
    width, height = _source_or_media_size(media, source_info)
    attrs = {
        "_ascend_mm_api_opt_local_path": source_info.get("local_path"),
        "_ascend_mm_api_opt_media_mode": source_info.get("media_mode"),
        "_ascend_mm_api_opt_media_uuid": source_info.get("media_uuid"),
        "_ascend_mm_api_opt_request_scope_key": source_info.get("request_scope_key"),
        "_ascend_mm_api_opt_source_key": source_info.get("source_key"),
        "_ascend_mm_api_opt_image_url": source_info.get("image_url"),
        "_phase2_local_path": source_info.get("local_path"),
        "_phase2_media_mode": source_info.get("media_mode"),
        "_phase2_media_uuid": source_info.get("media_uuid"),
        "_phase2_request_scope_key": source_info.get("request_scope_key"),
        "_phase2_source_key": source_info.get("source_key"),
        "_phase2_image_url": source_info.get("image_url"),
        "_ascend_mm_api_opt_phase3_width": width,
        "_ascend_mm_api_opt_phase3_height": height,
        "_phase3_width": width,
        "_phase3_height": height,
    }
    for attr, value in attrs.items():
        if value is None:
            continue
        try:
            setattr(media, attr, value)
        except Exception:
            pass
    return media


def _source_or_media_size(
    media,
    source_info: dict[str, str | None],
) -> tuple[int | None, int | None]:
    width = _int_or_none(source_info.get("width"))
    height = _int_or_none(source_info.get("height"))
    if width is not None and height is not None:
        return width, height
    return _media_size(media)


def _probe_image_size(filepath: Path) -> tuple[int | None, int | None]:
    try:
        from PIL import Image

        with Image.open(filepath) as image:
            width, height = image.size
        if isinstance(width, int) and isinstance(height, int):
            return width, height
    except Exception:
        return None, None
    return None, None


def _int_or_none(value) -> int | None:
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return None
    return None


def _media_size(media) -> tuple[int | None, int | None]:
    image = getattr(media, "media", media)
    size = getattr(image, "size", None)
    if (
        isinstance(size, tuple)
        and len(size) == 2
        and isinstance(size[0], int)
        and isinstance(size[1], int)
    ):
        return size[0], size[1]
    return None, None
