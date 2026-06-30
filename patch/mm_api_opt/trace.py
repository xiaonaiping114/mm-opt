#
# Copyright (c) 2026 Huawei Technologies Co., Ltd. All Rights Reserved.
# This file is a part of the vllm-ascend project.
#

from __future__ import annotations

import json
import os
import time
from typing import Any

from .envs import phase_at_least, trace_file


def append_trace(record: dict[str, Any]) -> None:
    if not phase_at_least(2):
        return
    enriched = {
        "ts": time.time(),
        "pid": os.getpid(),
        **record,
    }
    path = trace_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as fp:
        fp.write(json.dumps(enriched, ensure_ascii=True, sort_keys=True))
        fp.write("\n")


def append_api_profile(record: dict[str, Any]) -> None:
    if not phase_at_least(2):
        return
    from .envs import api_profile_dir
    profile_dir = api_profile_dir()
    if profile_dir is None:
        return
    enriched = {
        "ts_ns": time.perf_counter_ns(),
        "pid": os.getpid(),
        **record,
    }
    profile_dir.mkdir(parents=True, exist_ok=True)
    with open(profile_dir / 'api_profile.jsonl', 'a', encoding='utf-8') as fp:
        fp.write(json.dumps(enriched, ensure_ascii=True, sort_keys=True))
        fp.write("\n")
