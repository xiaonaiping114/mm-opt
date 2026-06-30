# phase2 第一版备份

备份时间：2026-06-30 03:06:45 GMT

备份来源：

```text
/vllm-workspace/vllm-ascend
```

备份目标：

```text
/data/xf/phase2-第一版备份/vllm-ascend
```

当前 git branch：

```text
HEAD
```

当前 git commit：

```text
80610e4438dba05011b05f89fc45d91e96992671
```

当前工作区状态：

```text
M vllm_ascend/patch/platform/__init__.py
?? csrc/build_out/
?? vllm_ascend/patch/mm_api_opt/
?? vllm_ascend/patch/platform/patch_mm_api_opt.py
```

本备份对应功能：

- `VLLM_ASCEND_MM_API_OPT_PHASE=2`
- API server 侧多模态图片 source metadata 识别与透传
- 不修改 vLLM 源码，只在 `vllm_ascend` 内 runtime patch

关键修改路径：

```text
vllm_ascend/patch/platform/__init__.py
vllm_ascend/patch/platform/patch_mm_api_opt.py
vllm_ascend/patch/mm_api_opt/__init__.py
vllm_ascend/patch/mm_api_opt/envs.py
vllm_ascend/patch/mm_api_opt/source.py
vllm_ascend/patch/mm_api_opt/mm_utils.py
vllm_ascend/patch/mm_api_opt/trace.py
```

启动关键环境变量：

```bash
export VLLM_ASCEND_MM_API_OPT_PHASE=2
export VLLM_ASCEND_MM_API_OPT_TRACE_FILE=/dev/null
```

正式性能测试结果记录见：

```text
/data/xf/phase3分析.md
/data/xf/results/mm_perf/mm_perf_phase2_off.json
/data/xf/results/mm_perf/mm_perf_phase2_on_rerun.json
```

说明：

- 备份时排除了 `.git`、`__pycache__` 和 `csrc/build_out`。
- `csrc/build_out` 是构建产物，不属于 phase2 第一版逻辑代码。
