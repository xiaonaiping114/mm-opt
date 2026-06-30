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
