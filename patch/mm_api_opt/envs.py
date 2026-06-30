#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#

from __future__ import annotations

import os
from pathlib import Path


def phase() -> int:
    raw = os.getenv("VLLM_ASCEND_MM_API_OPT_PHASE", "0").strip()
    try:
        return int(raw)
    except ValueError:
        return 0


def phase_at_least(target: int) -> bool:
    return phase() >= target


def enabled() -> bool:
    return phase_at_least(1)


def trace_file() -> Path:
    return Path(
        os.getenv(
            "VLLM_ASCEND_MM_API_OPT_TRACE_FILE",
            "/tmp/vllm_ascend_mm_api_opt.jsonl",
        )
    )


def api_profile_dir() -> Path | None:
    raw = os.getenv("VLLM_ASCEND_MM_API_OPT_API_PROFILE_DIR", "").strip()
    return Path(raw) if raw else None
