#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#

from __future__ import annotations

from pathlib import Path

from vllm_ascend.patch.mm_api_opt.envs import api_profile_dir, phase_at_least
from vllm_ascend.patch.mm_api_opt.mm_utils import (
    are_all_image_paths_local,
    extract_image_source_metadata_from_mm_data,
    extract_local_mm_paths_from_mm_data,
    normalize_image_source_metadata,
    normalize_local_mm_paths,
    request_uses_local_media,
)
from vllm_ascend.patch.mm_api_opt.source import (
    attach_source_metadata,
    resolve_image_source_info,
    stable_local_file_uuid,
)
from vllm_ascend.patch.mm_api_opt.trace import append_api_profile, append_trace


_SOURCE_PATCHED = False
_RENDERER_PATCHED = False
_OPENAI_CHAT_PATCHED = False
_INPUT_PROCESSOR_PATCHED = False
_API_PROFILE_PATCHED = False


def _patch_api_profile() -> None:
    global _API_PROFILE_PATCHED
    if _API_PROFILE_PATCHED:
        return
    try:
        from pyinstrument import Profiler
        from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat
    except Exception as exc:
        append_trace({"stage": "api_profile_patch_skipped", "error": repr(exc)})
        return

    if api_profile_dir() is None:
        return

    original_create = OpenAIServingChat.create_chat_completion
    if getattr(original_create, "__name__", "") == "_ascend_mm_api_opt_profiled_create_chat_completion":
        _API_PROFILE_PATCHED = True
        return

    async def _ascend_mm_api_opt_profiled_create_chat_completion(self, request, raw_request=None):
        profiler = Profiler(async_mode="enabled")
        profiler.start()
        start_ns = time.perf_counter_ns()
        try:
            return await original_create(self, request, raw_request)
        finally:
            profiler.stop()
            request_id = getattr(request, "request_id", None)
            profile_dir = api_profile_dir()
            if profile_dir is not None:
                profile_dir.mkdir(parents=True, exist_ok=True)
                suffix = request_id or f"pid{os.getpid()}-{time.time_ns()}"
                with (profile_dir / f"create_chat_completion-{suffix}.html").open("w", encoding="utf-8") as fp:
                    fp.write(profiler.output_html())
            append_api_profile({"stage": "create_chat_completion", "request_id": request_id, "duration_ms": (time.perf_counter_ns() - start_ns) / 1_000_000.0})

    OpenAIServingChat.create_chat_completion = _ascend_mm_api_opt_profiled_create_chat_completion
    _API_PROFILE_PATCHED = True


def _patch_source_identity() -> None:
    global _SOURCE_PATCHED
    if _SOURCE_PATCHED or not phase_at_least(1):
        return

    from PIL import Image
    from vllm.entrypoints.chat_utils import (
        AsyncMultiModalContentParser,
        MultiModalContentParser,
    )
    from vllm.multimodal.media.base import MediaWithBytes
    from vllm.multimodal.media.connector import MediaConnector
    from vllm.multimodal.media.image import ImageMediaIO

    if getattr(ImageMediaIO.load_file, "__name__", "") == "_ascend_mm_api_opt_load_file":
        _SOURCE_PATCHED = True
        return

    original_load_file = ImageMediaIO.load_file
    original_parse_image = MultiModalContentParser.parse_image
    original_async_image_with_uuid = AsyncMultiModalContentParser._image_with_uuid_async
    original_fetch_image = MediaConnector.fetch_image
    original_fetch_image_async = MediaConnector.fetch_image_async

    def _ascend_mm_api_opt_load_file(self, filepath: Path):
        media = original_load_file(self, filepath)
        if isinstance(media, MediaWithBytes):
            try:
                exif = media.media.getexif()
                exif[Image.ExifTags.Base.ImageID] = stable_local_file_uuid(Path(filepath))
            except Exception:
                pass
        return attach_source_metadata(
            media,
            resolve_image_source_info(self, str(Path(filepath)), None),
        )

    def _ascend_mm_api_opt_parse_image(
        self,
        image_url: str | None,
        uuid: str | None = None,
    ) -> None:
        source_info = resolve_image_source_info(self, image_url, uuid)
        append_trace(
            {
                "stage": "api_parse_image_source",
                "image_url": image_url,
                "media_mode": source_info.get("media_mode"),
                "local_path": source_info.get("local_path"),
                "request_scope_key": source_info.get("request_scope_key"),
                "source_key": source_info.get("source_key"),
            }
        )
        return original_parse_image(self, image_url, uuid=source_info.get("media_uuid"))

    async def _ascend_mm_api_opt_image_with_uuid_async(
        self,
        image_url: str | None,
        uuid: str | None,
    ):
        source_info = resolve_image_source_info(self, image_url, uuid)
        image, resolved_uuid = await original_async_image_with_uuid(
            self,
            image_url,
            source_info.get("media_uuid"),
        )
        image = attach_source_metadata(image, source_info)
        append_trace(
            {
                "stage": "api_parse_image_source_async",
                "image_url": image_url,
                "media_mode": source_info.get("media_mode"),
                "local_path": source_info.get("local_path"),
                "request_scope_key": source_info.get("request_scope_key"),
                "source_key": source_info.get("source_key"),
            }
        )
        return image, resolved_uuid

    def _ascend_mm_api_opt_fetch_image(self, image_url: str, *, image_mode: str = "RGB"):
        source_info = resolve_image_source_info(self, image_url, None)
        image = original_fetch_image(self, image_url, image_mode=image_mode)
        image = attach_source_metadata(image, source_info)
        append_trace(
            {
                "stage": "api_fetch_image_source",
                "image_url": image_url,
                "media_mode": source_info.get("media_mode"),
                "local_path": source_info.get("local_path"),
                "request_scope_key": source_info.get("request_scope_key"),
                "source_key": source_info.get("source_key"),
            }
        )
        return image

    async def _ascend_mm_api_opt_fetch_image_async(
        self,
        image_url: str,
        *,
        image_mode: str = "RGB",
    ):
        source_info = resolve_image_source_info(self, image_url, None)
        image = await original_fetch_image_async(
            self,
            image_url,
            image_mode=image_mode,
        )
        image = attach_source_metadata(image, source_info)
        append_trace(
            {
                "stage": "api_fetch_image_source_async",
                "image_url": image_url,
                "media_mode": source_info.get("media_mode"),
                "local_path": source_info.get("local_path"),
                "request_scope_key": source_info.get("request_scope_key"),
                "source_key": source_info.get("source_key"),
            }
        )
        return image

    ImageMediaIO.load_file = _ascend_mm_api_opt_load_file
    MultiModalContentParser.parse_image = _ascend_mm_api_opt_parse_image
    AsyncMultiModalContentParser._image_with_uuid_async = (
        _ascend_mm_api_opt_image_with_uuid_async
    )
    MediaConnector.fetch_image = _ascend_mm_api_opt_fetch_image
    MediaConnector.fetch_image_async = _ascend_mm_api_opt_fetch_image_async
    _SOURCE_PATCHED = True


def _patch_renderer_metadata() -> None:
    global _RENDERER_PATCHED
    if _RENDERER_PATCHED or not phase_at_least(2):
        return

    from vllm.renderers.base import BaseRenderer
    from vllm.renderers.hf import HfRenderer

    original_render_messages = HfRenderer.render_messages
    original_render_messages_async = HfRenderer.render_messages_async
    original_process_tokens = BaseRenderer._process_tokens
    original_process_tokens_async = BaseRenderer._process_tokens_async

    def _record_prompt_metadata(prompt: dict | None, stage: str) -> None:
        if not isinstance(prompt, dict):
            return
        mm_data = prompt.get("multi_modal_data")
        local_mm_paths = extract_local_mm_paths_from_mm_data(mm_data)
        image_source_metadata = extract_image_source_metadata_from_mm_data(mm_data)
        phase3_local_ready = request_uses_local_media(mm_data)
        prompt["phase3_local_mm_ready"] = phase3_local_ready
        if local_mm_paths:
            prompt["phase2_local_mm_paths"] = local_mm_paths
        if image_source_metadata:
            prompt["phase2_image_source_metadata"] = image_source_metadata
        if local_mm_paths or image_source_metadata:
            append_trace(
                {
                    "stage": stage,
                    "local_mm_paths": local_mm_paths,
                    "image_source_metadata": image_source_metadata,
                    "phase3_local_mm_ready": phase3_local_ready,
                }
            )

    def _ascend_mm_api_opt_render_messages(self, messages, params):
        conversation, prompt = original_render_messages(self, messages, params)
        _record_prompt_metadata(prompt if isinstance(prompt, dict) else None, "renderer_paths")
        return conversation, prompt

    async def _ascend_mm_api_opt_render_messages_async(self, messages, params):
        conversation, prompt = await original_render_messages_async(self, messages, params)
        _record_prompt_metadata(
            prompt if isinstance(prompt, dict) else None,
            "renderer_paths_async",
        )
        return conversation, prompt

    def _attach_renderer_metadata_to_inputs(prompt, inputs, stage: str):
        local_mm_paths = normalize_local_mm_paths(
            prompt.get("phase2_local_mm_paths") if isinstance(prompt, dict) else None
        )
        image_source_metadata = normalize_image_source_metadata(
            prompt.get("phase2_image_source_metadata")
            if isinstance(prompt, dict)
            else None
        )
        phase3_local_ready = bool(
            prompt.get("phase3_local_mm_ready") if isinstance(prompt, dict) else False
        )
        if isinstance(inputs, dict):
            if local_mm_paths:
                inputs["phase2_local_mm_paths"] = local_mm_paths
            if image_source_metadata:
                inputs["phase2_image_source_metadata"] = image_source_metadata
            inputs["phase3_local_mm_ready"] = phase3_local_ready
        if local_mm_paths or image_source_metadata:
            append_trace(
                {
                    "stage": stage,
                    "local_mm_paths": local_mm_paths,
                    "image_source_metadata": image_source_metadata,
                    "phase3_local_mm_ready": phase3_local_ready,
                }
            )
        return inputs

    def _ascend_mm_api_opt_process_tokens(self, prompt, *args, **kwargs):
        inputs = original_process_tokens(self, prompt, *args, **kwargs)
        return _attach_renderer_metadata_to_inputs(
            prompt,
            inputs,
            "renderer_process_tokens",
        )

    async def _ascend_mm_api_opt_process_tokens_async(self, prompt, *args, **kwargs):
        inputs = await original_process_tokens_async(self, prompt, *args, **kwargs)
        return _attach_renderer_metadata_to_inputs(
            prompt,
            inputs,
            "renderer_process_tokens_async",
        )

    HfRenderer.render_messages = _ascend_mm_api_opt_render_messages
    HfRenderer.render_messages_async = _ascend_mm_api_opt_render_messages_async
    BaseRenderer._process_tokens = _ascend_mm_api_opt_process_tokens
    BaseRenderer._process_tokens_async = _ascend_mm_api_opt_process_tokens_async
    _RENDERER_PATCHED = True


def _patch_openai_chat_metadata() -> None:
    global _OPENAI_CHAT_PATCHED
    if _OPENAI_CHAT_PATCHED or not phase_at_least(2):
        return

    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.entrypoints.openai.chat_completion.serving import OpenAIServingChat

    original_render_chat_request = OpenAIServingChat.render_chat_request
    original_to_sampling_params = ChatCompletionRequest.to_sampling_params

    async def _ascend_mm_api_opt_render_chat_request(self, request):
        result = await original_render_chat_request(self, request)
        if isinstance(result, tuple):
            _, engine_prompts = result
            path_queue = []
            ready_queue = []
            source_queue = []
            for prompt in engine_prompts:
                prompt_dict = prompt if isinstance(prompt, dict) else None
                mm_data = (
                    prompt_dict.get("multi_modal_data")
                    if prompt_dict is not None
                    else None
                )
                local_mm_paths = normalize_local_mm_paths(
                    prompt_dict.get("phase2_local_mm_paths")
                    if prompt_dict is not None
                    else None
                ) or extract_local_mm_paths_from_mm_data(mm_data)
                image_source_metadata = normalize_image_source_metadata(
                    prompt_dict.get("phase2_image_source_metadata")
                    if prompt_dict is not None
                    else None
                ) or extract_image_source_metadata_from_mm_data(mm_data)
                phase3_local_ready = bool(
                    prompt_dict.get("phase3_local_mm_ready")
                    if prompt_dict is not None
                    else False
                ) or request_uses_local_media(mm_data)
                path_queue.append(local_mm_paths)
                ready_queue.append(phase3_local_ready)
                source_queue.append(image_source_metadata)
            request.__dict__["_ascend_mm_api_opt_local_mm_paths_queue"] = path_queue
            request.__dict__["_ascend_mm_api_opt_local_ready_queue"] = ready_queue
            request.__dict__["_ascend_mm_api_opt_source_metadata_queue"] = source_queue
            request.__dict__["_ascend_mm_api_opt_base_vllm_xargs"] = dict(
                request.vllm_xargs or {}
            )
            append_trace(
                {
                    "stage": "chat_request_queue",
                    "queue": path_queue,
                    "source_metadata_queue": source_queue,
                    "phase3_local_mm_ready_queue": ready_queue,
                }
            )
        return result

    def _ascend_mm_api_opt_to_sampling_params(
        self,
        max_tokens,
        default_sampling_params,
    ):
        path_queue = self.__dict__.get("_ascend_mm_api_opt_local_mm_paths_queue")
        ready_queue = self.__dict__.get("_ascend_mm_api_opt_local_ready_queue")
        source_queue = self.__dict__.get("_ascend_mm_api_opt_source_metadata_queue")
        base_vllm_xargs = dict(
            self.__dict__.get("_ascend_mm_api_opt_base_vllm_xargs") or {}
        )

        current_paths = _pop_queue(path_queue)
        current_ready = bool(_pop_queue(ready_queue))
        current_source_metadata = _pop_queue(source_queue)

        merged_xargs = dict(base_vllm_xargs)
        if current_paths is not None:
            merged_xargs["phase2_local_mm_paths"] = current_paths
        if current_source_metadata is not None:
            merged_xargs["phase2_image_source_metadata"] = current_source_metadata
        if current_paths is not None or current_source_metadata is not None or current_ready:
            merged_xargs["phase3_local_mm_ready"] = current_ready
        self.vllm_xargs = merged_xargs or None

        if merged_xargs:
            append_trace(
                {
                    "stage": "chat_sampling_params",
                    "phase2_local_mm_paths": current_paths,
                    "phase2_image_source_metadata": current_source_metadata,
                    "phase3_local_mm_ready": current_ready,
                }
            )
        return original_to_sampling_params(self, max_tokens, default_sampling_params)

    OpenAIServingChat.render_chat_request = _ascend_mm_api_opt_render_chat_request
    ChatCompletionRequest.to_sampling_params = _ascend_mm_api_opt_to_sampling_params
    _OPENAI_CHAT_PATCHED = True


def _patch_input_processor_metadata() -> None:
    global _INPUT_PROCESSOR_PATCHED
    if _INPUT_PROCESSOR_PATCHED or not phase_at_least(2):
        return

    from vllm.v1.engine.input_processor import InputProcessor

    original_process_inputs = InputProcessor.process_inputs

    def _ascend_mm_api_opt_process_inputs(
        self,
        request_id,
        prompt,
        params,
        supported_tasks,
        arrival_time=None,
        lora_request=None,
        tokenization_kwargs=None,
        trace_headers=None,
        priority=0,
        data_parallel_rank=None,
        resumable=False,
    ):
        raw_local_mm_paths = None
        raw_image_source_metadata = None
        raw_phase3_local_ready = False
        if isinstance(prompt, dict):
            raw_local_mm_paths = normalize_local_mm_paths(
                prompt.get("phase2_local_mm_paths")
            )
            raw_image_source_metadata = normalize_image_source_metadata(
                prompt.get("phase2_image_source_metadata")
            )
            raw_phase3_local_ready = bool(prompt.get("phase3_local_mm_ready"))

        processed_prompt = prompt
        processed_tokenization_kwargs = tokenization_kwargs
        if not (isinstance(prompt, dict) and "type" in prompt):
            processed_prompt = self.input_preprocessor.preprocess(
                prompt,
                tokenization_kwargs=tokenization_kwargs,
            )
            processed_tokenization_kwargs = None

        request = original_process_inputs(
            self,
            request_id,
            processed_prompt,
            params,
            supported_tasks,
            arrival_time=arrival_time,
            lora_request=lora_request,
            tokenization_kwargs=processed_tokenization_kwargs,
            trace_headers=trace_headers,
            priority=priority,
            data_parallel_rank=data_parallel_rank,
            resumable=resumable,
        )

        local_mm_paths = raw_local_mm_paths
        image_source_metadata = raw_image_source_metadata
        phase3_local_ready = raw_phase3_local_ready
        if isinstance(processed_prompt, dict):
            local_mm_paths = normalize_local_mm_paths(
                processed_prompt.get("phase2_local_mm_paths")
            ) or local_mm_paths
            image_source_metadata = normalize_image_source_metadata(
                processed_prompt.get("phase2_image_source_metadata")
            ) or image_source_metadata
            phase3_local_ready = bool(
                processed_prompt.get("phase3_local_mm_ready", phase3_local_ready)
            )

        if request.sampling_params is not None:
            extra_args = dict(request.sampling_params.extra_args or {})
            if local_mm_paths is not None:
                extra_args["phase2_local_mm_paths"] = local_mm_paths
                extra_args["phase3_local_mm_ready"] = (
                    phase3_local_ready
                    and are_all_image_paths_local(
                        local_mm_paths,
                        expected_count=len(local_mm_paths["image"]),
                    )
                )
            elif phase3_local_ready:
                extra_args["phase3_local_mm_ready"] = phase3_local_ready
            if image_source_metadata is not None:
                extra_args["phase2_image_source_metadata"] = image_source_metadata
            request.sampling_params.extra_args = extra_args

        if local_mm_paths is not None or image_source_metadata is not None:
            append_trace(
                {
                    "stage": "engine_input",
                    "request_id": request.request_id,
                    "local_mm_paths": local_mm_paths,
                    "image_source_metadata": image_source_metadata,
                    "phase3_local_mm_ready": (
                        request.sampling_params.extra_args.get("phase3_local_mm_ready")
                        if request.sampling_params is not None
                        and isinstance(request.sampling_params.extra_args, dict)
                        else None
                    ),
                }
            )
        return request

    InputProcessor.process_inputs = _ascend_mm_api_opt_process_inputs
    _INPUT_PROCESSOR_PATCHED = True


def _pop_queue(queue):
    if isinstance(queue, list) and queue:
        return queue.pop(0)
    return None


_patch_source_identity()
_patch_renderer_metadata()
_patch_openai_chat_metadata()
_patch_input_processor_metadata()


def patch_mm_api_opt() -> None:
    _patch_api_profile()
    _patch_source_identity()
    _patch_renderer_metadata()
    _patch_openai_chat_metadata()
    _patch_input_processor_metadata()
    if phase_at_least(3):
        from vllm_ascend.patch.mm_api_opt.direct_encode import patch_phase3_direct_encode
        patch_phase3_direct_encode()


patch_mm_api_opt()
