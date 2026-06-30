#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#

from __future__ import annotations

import os
import traceback
from pathlib import Path
from typing import Any

from .envs import phase_at_least
from .mm_utils import (
    estimate_item_size,
    extract_image_paths_for_request,
    phase3_request_uses_local_media_for_req_state,
)
from .trace import append_trace


_DIRECT_ENCODE_PATCHED = False
_PARSER_PATCHED = False
_PHASE3_PROCESSOR_BUNDLE_ATTR = "_ascend_mm_api_opt_phase3_processor_bundle"


def patch_phase3_direct_encode() -> None:
    if not phase_at_least(3):
        return
    _patch_qwen_grid_only_parser()
    _patch_worker_direct_encode()


def _patch_qwen_grid_only_parser() -> None:
    global _PARSER_PATCHED
    if _PARSER_PATCHED:
        return

    try:
        from transformers.feature_extraction_utils import BatchFeature
        from vllm.model_executor.models.qwen2_vl import (
            Qwen2VLMultiModalDataParser,
            _create_qwen2vl_field_factory,
        )
        from vllm.multimodal.inputs import MultiModalKwargsItems
        from vllm.multimodal.parse import ModalityDataItems
    except Exception as exc:
        append_trace(
            {
                "stage": "phase3_qwen_parser_patch_skipped",
                "error": repr(exc),
            }
        )
        return

    if getattr(
        Qwen2VLMultiModalDataParser._parse_image_data,
        "__name__",
        "",
    ) == "_ascend_mm_api_opt_phase3_parse_image_data":
        _PARSER_PATCHED = True
        return

    original_parse_image_data = Qwen2VLMultiModalDataParser._parse_image_data

    class _Phase3GridItems(ModalityDataItems[dict, dict]):
        def __init__(self, data: dict, modality: str, fields_factory):
            super().__init__(data, modality)
            self._kwargs = MultiModalKwargsItems.from_hf_inputs(
                BatchFeature(dict(data)),
                fields_factory(data),
            )

        def get_count(self) -> int:
            return len(self._kwargs[self.modality])

        def get(self, index: int):
            return self._kwargs[self.modality][index].get_data()

        def get_processor_data(self):
            return {}

        def get_passthrough_data(self):
            return self.data

    def _ascend_mm_api_opt_phase3_parse_image_data(self, data):
        if (
            phase_at_least(3)
            and isinstance(data, dict)
            and "image_grid_thw" in data
            and "image_embeds" not in data
        ):
            return _Phase3GridItems(
                data,
                modality="image",
                fields_factory=_create_qwen2vl_field_factory(
                    self._spatial_merge_size
                ),
            )
        return original_parse_image_data(self, data)

    Qwen2VLMultiModalDataParser._parse_image_data = (
        _ascend_mm_api_opt_phase3_parse_image_data
    )
    _PARSER_PATCHED = True


def _patch_worker_direct_encode() -> None:
    global _DIRECT_ENCODE_PATCHED
    if _DIRECT_ENCODE_PATCHED or _env_flag("VLLM_ASCEND_MM_API_OPT_DISABLE_DIRECT_ENCODE"):
        return

    try:
        from vllm.v1.worker.gpu_model_runner import GPUModelRunner
    except Exception as exc:
        append_trace(
            {
                "stage": "phase3_worker_patch_skipped",
                "error": repr(exc),
            }
        )
        return

    if getattr(GPUModelRunner._execute_mm_encoder, "__name__", "") == (
        "_ascend_mm_api_opt_execute_mm_encoder"
    ):
        _DIRECT_ENCODE_PATCHED = True
        return

    original_execute = GPUModelRunner._execute_mm_encoder

    def _ascend_mm_api_opt_execute_mm_encoder(self, scheduler_output):
        if not phase_at_least(3):
            return original_execute(self, scheduler_output)

        scheduled = getattr(scheduler_output, "scheduled_encoder_inputs", None)
        if not scheduled:
            return original_execute(self, scheduler_output)

        fallback_scheduled: dict[str, list[int]] = {}
        handled_any = False

        for req_id, input_ids in scheduled.items():
            try:
                status = _direct_encode_request(self, req_id, list(input_ids))
            except Exception as exc:
                fallback_scheduled[req_id] = list(input_ids)
                append_trace(
                    {
                        "stage": "worker_phase3_stock_fallback_error",
                        "request_id": req_id,
                        "error": repr(exc),
                        "traceback": traceback.format_exc(),
                    }
                )
                continue

            if status == "handled":
                handled_any = True
            else:
                fallback_scheduled[req_id] = list(input_ids)

        if not handled_any:
            return original_execute(self, scheduler_output)

        if not fallback_scheduled:
            return []

        original_scheduled = scheduler_output.scheduled_encoder_inputs
        scheduler_output.scheduled_encoder_inputs = fallback_scheduled
        try:
            return original_execute(self, scheduler_output)
        finally:
            scheduler_output.scheduled_encoder_inputs = original_scheduled

    GPUModelRunner._execute_mm_encoder = _ascend_mm_api_opt_execute_mm_encoder
    _DIRECT_ENCODE_PATCHED = True


def _direct_encode_request(model_runner, req_id: str, input_ids: list[int]) -> str:
    req_state = model_runner.requests[req_id]
    if not phase3_request_uses_local_media_for_req_state(req_state):
        append_trace(
            {
                "stage": "worker_phase3_stock_fallback_nonlocal",
                "request_id": req_id,
            }
        )
        return "fallback"

    image_features = []
    image_feature_indices: list[int] = []
    scheduled_modalities: list[str] = []
    for mm_input_id in input_ids:
        feature = req_state.mm_features[mm_input_id]
        scheduled_modalities.append(str(feature.modality))
        if feature.modality != "image":
            append_trace(
                {
                    "stage": "worker_phase3_stock_fallback_unsupported_modality",
                    "request_id": req_id,
                    "scheduled_modalities": scheduled_modalities,
                }
            )
            return "fallback"
        if feature.data is None:
            append_trace(
                {
                    "stage": "worker_phase3_stock_fallback_empty_feature_data",
                    "request_id": req_id,
                }
            )
            return "fallback"
        image_features.append(feature)
        image_feature_indices.append(mm_input_id)

    if not image_features:
        return "fallback"

    all_image_paths = extract_image_paths_for_request(req_state)
    image_path_by_feature_idx: dict[int, str | None] = {}
    image_seen = 0
    for feature_idx, feature in enumerate(req_state.mm_features):
        if feature.modality != "image":
            continue
        image_path_by_feature_idx[feature_idx] = (
            all_image_paths[image_seen] if image_seen < len(all_image_paths) else None
        )
        image_seen += 1

    image_paths = [
        image_path_by_feature_idx.get(idx) for idx in image_feature_indices
    ]
    if not all(isinstance(path, str) for path in image_paths):
        append_trace(
            {
                "stage": "worker_phase3_stock_fallback_missing_path",
                "request_id": req_id,
                "image_paths": image_paths,
            }
        )
        return "fallback"

    return _encode_local_images_and_fill_cache(
        model_runner,
        req_id=req_id,
        image_features=image_features,
        image_paths=[str(path) for path in image_paths],
    )


def _encode_local_images_and_fill_cache(
    model_runner,
    *,
    req_id: str,
    image_features: list[Any],
    image_paths: list[str],
) -> str:
    import torch
    from vllm.distributed import (
        get_tensor_model_parallel_rank,
        get_tensor_model_parallel_world_size,
        tensor_model_parallel_all_gather,
    )
    from vllm.model_executor.models.vision import get_load_balance_assignment
    from vllm.multimodal.inputs import MultiModalKwargsItems
    from vllm.multimodal.utils import group_and_batch_mm_kwargs
    from vllm.v1.worker.utils import sanity_check_mm_encoder_outputs

    tp_size = get_tensor_model_parallel_world_size()
    tp_rank = get_tensor_model_parallel_rank()
    sizes = [estimate_item_size(feature.data) for feature in image_features]
    order, counts, loads = get_load_balance_assignment(sizes, tp_size)
    prefix = [0]
    for count in counts:
        prefix.append(prefix[-1] + count)
    local_indices = list(order[prefix[tp_rank] : prefix[tp_rank + 1]])
    local_paths = [image_paths[idx] for idx in local_indices]

    processor, image_io = _get_phase3_processor_bundle(model_runner)
    local_images = _load_worker_local_images(image_io, local_paths)
    mm_data_items = processor.info.parse_mm_data({"image": local_images}, validate=False)
    mm_processed_data = processor._apply_hf_processor_mm_only(
        mm_data_items,
        hf_processor_mm_kwargs={},
        tokenization_kwargs={},
    )
    mm_kwargs = MultiModalKwargsItems.from_hf_inputs(
        mm_processed_data,
        processor._get_mm_fields_config(mm_processed_data, {}),
    )
    local_items = list(mm_kwargs.get("image", []))

    model = model_runner.model
    local_mm_kwargs = [("image", item) for item in local_items]
    local_outputs = []
    original_use_data_parallel = getattr(model, "use_data_parallel", None)
    if original_use_data_parallel is not None:
        model.use_data_parallel = False
    try:
        for _, num_items, mm_kwargs_batch in group_and_batch_mm_kwargs(
            local_mm_kwargs,
            device=model_runner.device,
            pin_memory=model_runner.pin_memory,
        ):
            batch_outputs = model.embed_multimodal(**mm_kwargs_batch)
            sanity_check_mm_encoder_outputs(batch_outputs, expected_num_items=num_items)
            local_outputs.extend(batch_outputs)
    finally:
        if original_use_data_parallel is not None:
            model.use_data_parallel = original_use_data_parallel

    output_sizes = [int(feature.mm_position.get_num_embeds()) for feature in image_features]
    grouped_output_lens = []
    for rank in range(tp_size):
        rank_indices = order[prefix[rank] : prefix[rank + 1]]
        grouped_output_lens.append(sum(output_sizes[idx] for idx in rank_indices))

    hidden_size = 0
    if local_outputs:
        local_cat = torch.cat(local_outputs, dim=0)
        hidden_size = int(local_cat.shape[1])
    else:
        visual = getattr(model, "visual", None)
        hidden_size = int(getattr(visual, "out_hidden_size", 0) or 0)
        if hidden_size <= 0:
            hidden_size = int(getattr(model_runner.model_config, "hidden_size", 0) or 1)
        dtype = getattr(visual, "dtype", torch.float32)
        local_cat = torch.empty((0, hidden_size), device=model_runner.device, dtype=dtype)

    max_len_per_rank = max(grouped_output_lens) if grouped_output_lens else 0
    if local_cat.shape[0] < max_len_per_rank:
        pad = torch.empty(
            (max_len_per_rank - local_cat.shape[0], hidden_size),
            device=local_cat.device,
            dtype=local_cat.dtype,
        )
        local_padded = torch.cat([local_cat, pad], dim=0)
    else:
        local_padded = local_cat

    gathered = tensor_model_parallel_all_gather(local_padded.contiguous(), dim=0)

    rank_embeddings = []
    for rank in range(tp_size):
        start = rank * max_len_per_rank
        end = start + grouped_output_lens[rank]
        rank_embeddings.append(gathered[start:end])

    original_order_embeddings = [None] * len(image_features)
    current_idx = 0
    for rank in range(tp_size):
        count = counts[rank]
        rank_indices = order[current_idx : current_idx + count]
        rank_embed = rank_embeddings[rank]
        embed_start = 0
        for image_idx in rank_indices:
            image_len = output_sizes[image_idx]
            original_order_embeddings[image_idx] = rank_embed[
                embed_start : embed_start + image_len
            ]
            embed_start += image_len
        current_idx += count

    if any(embed is None for embed in original_order_embeddings):
        raise RuntimeError("phase3 direct encode did not gather all image embeddings")

    for feature, encoder_output in zip(image_features, original_order_embeddings):
        model_runner.encoder_cache[feature.identifier] = encoder_output
        model_runner.maybe_save_ec_to_connector(
            model_runner.encoder_cache,
            feature.identifier,
        )

    append_trace(
        {
            "stage": "worker_phase3_direct_encode",
            "request_id": req_id,
            "tp_rank": tp_rank,
            "tp_size": tp_size,
            "total_images": len(image_features),
            "local_indices": local_indices,
            "local_image_count": len(local_paths),
            "gpu_sample_counts": list(counts),
            "gpu_loads": list(loads),
        }
    )
    return "handled"


def _get_phase3_processor_bundle(model_runner):
    bundle = getattr(model_runner, _PHASE3_PROCESSOR_BUNDLE_ATTR, None)
    if bundle is not None:
        return bundle

    from vllm.multimodal import MULTIMODAL_REGISTRY
    from vllm.multimodal.media.image import ImageMediaIO

    processor = MULTIMODAL_REGISTRY.create_processor(
        model_runner.model_config,
        cache=None,
    )
    image_io = ImageMediaIO(image_mode="RGB")
    bundle = (processor, image_io)
    setattr(model_runner, _PHASE3_PROCESSOR_BUNDLE_ATTR, bundle)
    append_trace({"stage": "worker_phase3_processor_cached"})
    return bundle


def _load_worker_local_images(image_io, local_paths: list[str]):
    from PIL import Image

    images = []
    for path in local_paths:
        with Image.open(Path(path)) as image:
            image.load()
            converted = image_io._convert_image_mode(image)
            if converted is image:
                converted = image.copy()
            images.append(converted)
    return images


def _env_flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in {"1", "true", "yes", "on"}
