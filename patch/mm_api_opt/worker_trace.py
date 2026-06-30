#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#

from __future__ import annotations

from typing import Any

from .envs import phase_at_least
from .trace import append_trace


_WORKER_TRACE_PATCHED = False


def patch_worker_trace() -> None:
    global _WORKER_TRACE_PATCHED
    if _WORKER_TRACE_PATCHED or not phase_at_least(3):
        return

    from vllm.v1.worker.gpu_input_batch import CachedRequestState, InputBatch

    original_post_init = CachedRequestState.__post_init__
    original_add_request = InputBatch.add_request

    def _ascend_mm_api_opt_cached_request_post_init(self):
        original_post_init(self)
        _trace_cached_request_state(self, "worker_cached_request_state")

    def _ascend_mm_api_opt_add_request(self, request):
        _trace_cached_request_state(request, "worker_input_batch_add_request")
        return original_add_request(self, request)

    CachedRequestState.__post_init__ = _ascend_mm_api_opt_cached_request_post_init
    InputBatch.add_request = _ascend_mm_api_opt_add_request
    _WORKER_TRACE_PATCHED = True


def _trace_cached_request_state(request, stage: str) -> None:
    extra_args = _sampling_extra_args(getattr(request, "sampling_params", None))
    phase2_local_mm_paths = extra_args.get("phase2_local_mm_paths")
    phase2_image_source_metadata = extra_args.get("phase2_image_source_metadata")
    phase3_local_mm_ready = extra_args.get("phase3_local_mm_ready")
    mm_features = getattr(request, "mm_features", None)

    if not (
        phase2_local_mm_paths is not None
        or phase2_image_source_metadata is not None
        or phase3_local_mm_ready is not None
        or mm_features
    ):
        return

    append_trace(
        {
            "stage": stage,
            "request_id": getattr(request, "req_id", None),
            "num_prompt_tokens": getattr(request, "num_prompt_tokens", None),
            "num_mm_features": len(mm_features) if isinstance(mm_features, list) else 0,
            "mm_features": _summarize_mm_features(mm_features),
            "phase2_local_mm_paths": phase2_local_mm_paths,
            "phase2_image_source_metadata": phase2_image_source_metadata,
            "phase3_local_mm_ready": phase3_local_mm_ready,
        }
    )


def _sampling_extra_args(sampling_params) -> dict[str, Any]:
    extra_args = getattr(sampling_params, "extra_args", None)
    if not isinstance(extra_args, dict):
        return {}
    return dict(extra_args)


def _summarize_mm_features(mm_features) -> list[dict[str, Any]]:
    if not isinstance(mm_features, list):
        return []

    summarized: list[dict[str, Any]] = []
    for feature in mm_features:
        summarized.append(
            {
                "modality": getattr(feature, "modality", None),
                "identifier": getattr(feature, "identifier", None),
                "mm_position": _summarize_mm_position(
                    getattr(feature, "mm_position", None)
                ),
                "data_type": type(getattr(feature, "data", None)).__name__,
            }
        )
    return summarized


def _summarize_mm_position(mm_position) -> dict[str, Any] | None:
    if mm_position is None:
        return None
    return {
        "offset": getattr(mm_position, "offset", None),
        "length": getattr(mm_position, "length", None),
    }
