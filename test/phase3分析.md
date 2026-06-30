# vllm-api-server-opt 工程分析

## 1. 工程定位

`vllm-api-server-opt` 不是对 vLLM 源码做大改，而是一个围绕 `vllm + vllm_ascend` 的运行期优化交付工程。

它的目标很明确：

- 把多模态请求里的重型 CPU 工作从 API server 下沉到 worker 侧
- 在不修改 site-packages 中 `vllm` / `vllm-ascend` 源码的前提下完成优化
- 通过插件注册、运行期 patch、启动脚本和 benchmark 工具，把优化链路跑通、测通、量化收益

仓库里当前的主线判断是：

- `phase3 direct encode` 是当前核心主方案
- `phase4` 是在 `phase3` 基础上补齐 `http` 输入和缓存可靠性能力
- 历史上的 `phase3-local-only / local-plus` 不再推荐

## 2. 基于什么版本

这个仓库里没有把 `vllm` 或 `vllm-ascend` 的具体 release / commit 版本写死在依赖文件里。

从仓库内容可以严谨确认的是：

- 目标环境已经安装了 `vllm`
- 目标环境已经安装了 `vllm_ascend`
- 启动入口仍然是原始的 `python -m vllm.entrypoints.openai.api_server`
- 运行时显式使用了 `VLLM_USE_V1=1`

因此，这个工程更像是“基于现有 vLLM / vLLM Ascend 安装环境的 patch 交付”，而不是“锁定某个上游版本后重新构建的发行版”。

## 3. 它做了什么

### 3.1 phase0

只做基线和统一打点，作为后续对比基准。

### 3.2 phase1

重点是稳定本地图片 identity。

仓库里使用了基于以下信息生成稳定 UUID 的方式：

- `realpath`
- `mtime_ns`
- `size`

这一步主要解决的是本地文件在重复请求时 identity 不稳定的问题。

### 3.3 phase2

重点是把请求链路上的元数据往后透传。

它会 patch 这些关键位置：

- `HfRenderer.render_messages`
- `BaseRenderer._process_multimodal`
- `BaseRenderer._process_tokens`
- `OpenAIServingChat.render_chat_request`
- `ChatCompletionRequest.to_sampling_params`

它会把这些信息一路传递下去：

- `phase2_local_mm_paths`
- `phase2_image_source_metadata`
- `phase3_local_mm_ready`

这一步的价值是让后续 worker 知道：

- 当前输入是什么模式
- 来源信息是什么
- 能不能走 phase3 的 direct encode

### 3.4 phase3

这是主优化方案，核心是 `direct encode`。

它的核心思想是：

- API server 只保留请求解析、tokenizer、source identity、metadata 和 grid 信息
- 图片读取、decode、HF preprocess、direct encode、all-gather、encoder cache 回填下沉到 TP worker 侧

换句话说，API server 不再承担多模态重处理热点，worker 侧承担主要 CPU 开销。

### 3.5 phase4

这是针对 `http` 输入的专项优化。

它的做法是：

- 先把 `http` 资源 materialize 到本地缓存
- 再复用 phase3 的 worker 侧 direct encode 链路

同时补上了：

- HTTP cache
- TTL
- 容量控制
- 坏缓存识别
- 自愈
- 失败回退可观测

## 4. 启动方式

统一启动脚本是 [bundle/start_phase_server.sh](/data/xf/vllm-api-server-opt/bundle/start_phase_server.sh)。

它做的事情主要有：

1. 把 `bundle/` 加入 `PYTHONPATH`
2. 设置 `VLLM_PLUGINS=phase2_local_plugin,ascend`
3. 根据 `VLLM_ASCEND_API_OPT_PHASE` 决定启用哪些 patch
4. 最终仍然执行原始的 `vllm.entrypoints.openai.api_server`

这说明它不是替换掉 vLLM，而是通过插件机制接管关键路径。

## 5. 测试方式

这个工程的测试不是单点 smoke，而是分层做的。

### 5.1 基础 smoke

最基础的是：

```bash
curl -s http://127.0.0.1:8000/v1/models
```

### 5.2 phase1 cache hit 验证

仓库里有专门脚本：

- `scripts/phase1_repeat_hit_test.py`

### 5.3 phase3 功能与精度对比

文档推荐先看：

- `phase0` vs `phase3 direct encode`

重点关注：

- `L0`
- `L0.5`
- `MME`

### 5.4 phase4 三 transport 精度矩阵

有专门脚本：

- `scripts/run_phase4_precision_matrix.py`

它覆盖三种输入模式：

- `local_path`
- `http`
- `base64`

同时覆盖三套任务：

- `L0`
- `L0.5`
- `MME`

### 5.5 phase4 可靠性 smoke

有专门脚本：

- `scripts/phase4_reliability_smoke.py`

它重点验证：

- 坏缓存识别与自愈
- 缓存上限与容量清退
- 失败回退可观测

## 6. 性能收益

仓库 README 给出的典型收益是：

- TTFT 从约 `3205 ms` 降到约 `1750 ms`
- E2E 从约 `7645 ms` 降到约 `6295 ms`

收益来源主要是：

- 减少 API server 侧 image I/O
- 减少 decode
- 减少 HF preprocess
- 减少 hash
- 减少 cache / shm copy
- 减少序列化开销
- 把重型多模态处理迁移到多个 TP worker 进程并发执行

这套收益逻辑是成立的，因为 worker 本身就是多进程 TP 结构，天然更适合做并发图像处理。

## 7. 精度结果

仓库里给出的 phase4/tp4 精度结果如下：

| Transport | L0 | L0.5 | MME exact_acc | MME perception | MME reasoning |
|---|---:|---:|---:|---:|---:|
| local path | 10/10 | 23/40 = 0.5750 | 80.7498 | 1585.9953 | 567.1429 |
| http | 10/10 | 24/40 = 0.6000 | 80.7919 | 1582.4806 | 574.6429 |
| base64 | 10/10 | 24/40 = 0.6000 | 80.8340 | 1586.7159 | 574.6429 |

整体看：

- `L0` 全部通过
- `L0.5` 上 `http` / `base64` 略优于 `local_path`
- `MME` 上三者差距很小

所以这个工程不是“拿性能换精度”，而是做到性能和稳定性同时可接受。

## 8. 我的判断

我的结论是，这个工程已经不是概念验证，而是一套完整的系统化优化交付。

它的优点：

- 路线清楚
- phase 切分明确
- 不改上游安装环境
- 有完整的测试、benchmark、可靠性验证
- 把回退和观测一起考虑进去了

它的代价：

- patch 面大
- 对 `vllm` / `vllm-ascend` 内部实现依赖重
- 运行参数和环境变量较多
- 上游接口漂移后适配成本会比较高

一句话总结：

`vllm-api-server-opt` 是一套把多模态前处理从 API server 下沉到 worker 的运行期优化工程，目标不是“改得最少”，而是“在可回退、可验证的前提下把链路真正跑快”。


---

# vllm_ascend 当前落地记录：phase1/phase2 链路打通

记录时间：2026-06-29

本节记录的是把 `vllm-api-server-opt` 的方案迁移到当前 `vllm_ascend` 时，已经完成并验证通过的第一阶段工作。这里的“阶段”不是完整 phase3 direct encode，而是 phase3 所需的 API server 侧前置链路：图片来源识别、metadata 透传、trace 验证。

当前结论：

- 已经在 `vllm_ascend` 内实现运行期 patch，不修改 vLLM 源码。
- 已经打通 `base64` 图片请求从 API server 到 `engine_input` 的 metadata 传递链路。
- 当前完成的是 `VLLM_ASCEND_MM_API_OPT_PHASE=2`。
- 还没有实现 worker 侧 direct encode，所以当前版本不应该预期有 phase3 性能收益。

## 1. 实际代码位置

有两个目录需要区分：

- `/data/xf/vllm-ascend`：用户目录下的代码副本，便于查看和保存。
- `/vllm-workspace/vllm-ascend`：实际 `vllm serve` 使用的源码目录。

本阶段两个目录都同步了同样的 patch，但验证以 `/vllm-workspace/vllm-ascend` 为准。

新增目录：

```text
vllm_ascend/patch/mm_api_opt/
```

新增文件：

```text
vllm_ascend/patch/mm_api_opt/__init__.py
vllm_ascend/patch/mm_api_opt/envs.py
vllm_ascend/patch/mm_api_opt/trace.py
vllm_ascend/patch/mm_api_opt/source.py
vllm_ascend/patch/mm_api_opt/mm_utils.py
vllm_ascend/patch/platform/patch_mm_api_opt.py
```

修改文件：

```text
vllm_ascend/patch/platform/__init__.py
```

在 `platform/__init__.py` 中增加条件导入：

```python
if os.getenv("VLLM_ASCEND_MM_API_OPT_PHASE", "0") != "0":
    import vllm_ascend.patch.platform.patch_mm_api_opt  # noqa
```

这保证不开环境变量时不启用新 patch。

## 2. 环境变量

核心开关：

```bash
export VLLM_ASCEND_MM_API_OPT_PHASE=2
```

含义：

- `0` 或不设置：关闭本优化 patch。
- `1`：只开启图片来源识别和 source metadata 打标。
- `2`：开启 API server 到 engine input 的 metadata 传递链路。

trace 文件：

```bash
export VLLM_ASCEND_MM_API_OPT_TRACE_FILE=/tmp/vllm_ascend_mm_api_opt_stage1.jsonl
```

建议验证时一定开启 trace，否则只能从功能行为判断，无法确认 metadata 是否真的传到了后面。

启动示例：

```bash
cd /data
export HF_HOME=/data/huggingface_home
export HF_HUB_CACHE=/data/huggingface_home/hub
export VLLM_ASCEND_MM_API_OPT_PHASE=2
export VLLM_ASCEND_MM_API_OPT_TRACE_FILE=/tmp/vllm_ascend_mm_api_opt_stage1.jsonl

vllm serve Qwen/Qwen3.5-0.8B
```

后台启动示例：

```bash
cd /data
rm -f /tmp/vllm_ascend_mm_api_opt_stage1.jsonl /data/xf/vllm-qwen35.log

setsid -f bash -lc "cd /data && \
  export HF_HOME=/data/huggingface_home \
  HF_HUB_CACHE=/data/huggingface_home/hub \
  VLLM_ASCEND_MM_API_OPT_PHASE=2 \
  VLLM_ASCEND_MM_API_OPT_TRACE_FILE=/tmp/vllm_ascend_mm_api_opt_stage1.jsonl && \
  exec vllm serve Qwen/Qwen3.5-0.8B > /data/xf/vllm-qwen35.log 2>&1 < /dev/null"
```

## 3. 当前 patch 的代码路径

`patch_mm_api_opt.py` 当前 patch 了这些上游对象：

```text
ImageMediaIO.load_file
MultiModalContentParser.parse_image
AsyncMultiModalContentParser._image_with_uuid_async
MediaConnector.fetch_image
MediaConnector.fetch_image_async
HfRenderer.render_messages
HfRenderer.render_messages_async
BaseRenderer._process_tokens
BaseRenderer._process_tokens_async
OpenAIServingChat.render_chat_request
ChatCompletionRequest.to_sampling_params
InputProcessor.process_inputs
```

这些 patch 分成四层。

### 3.1 来源识别层

对应函数：

```text
ImageMediaIO.load_file
MultiModalContentParser.parse_image
AsyncMultiModalContentParser._image_with_uuid_async
MediaConnector.fetch_image
MediaConnector.fetch_image_async
```

作用：

- 识别图片来自 `local_path`、`http`、还是 `base64`。
- 为图片对象打上 `_ascend_mm_api_opt_*` 属性。
- 生成可追踪的 source metadata。

当前支持的核心字段：

```text
media_mode
local_path
media_uuid
request_scope_key
source_key
image_url
```

`local_path` 的 identity 使用：

```text
realpath | mtime_ns | size
```

`base64` 请求会生成 request scope 级别的 source key，例如：

```text
base64:req:<request_scope_key>:image:0
```

### 3.2 renderer metadata 层

对应函数：

```text
HfRenderer.render_messages
HfRenderer.render_messages_async
BaseRenderer._process_tokens
BaseRenderer._process_tokens_async
```

作用：

- 从 `multi_modal_data` 中提取图片对象上挂的 metadata。
- 写入 prompt 字段：

```text
phase2_local_mm_paths
phase2_image_source_metadata
phase3_local_mm_ready
```

- 再把这些字段写回最终的 `engine_input`。

注意：这次验证中发现 OpenAI chat completion 走的是 async 路径：

```text
render_chat_async -> process_for_engine_async -> BaseRenderer._process_tokens_async
```

最初只 patch 同步 `_process_tokens` 时，`renderer_paths_async` 能看到 metadata，但 `chat_request_queue` 仍然是 `[None]`。补上 `BaseRenderer._process_tokens_async` 后链路才完整打通。

这是本阶段最关键的修复点。

### 3.3 OpenAI chat 请求层

对应函数：

```text
OpenAIServingChat.render_chat_request
ChatCompletionRequest.to_sampling_params
```

作用：

- 在 `render_chat_request` 返回 `engine_prompts` 后，收集每个 prompt 上的 phase2 metadata。
- 存入 request 对象上的短队列：

```text
_ascend_mm_api_opt_local_mm_paths_queue
_ascend_mm_api_opt_local_ready_queue
_ascend_mm_api_opt_source_metadata_queue
```

- 在 `to_sampling_params` 中把当前 prompt 对应的 metadata 写入：

```text
request.vllm_xargs
```

最终进入：

```text
sampling_params.extra_args
```

### 3.4 engine input 层

对应函数：

```text
InputProcessor.process_inputs
```

作用：

- 从 prompt 或 `sampling_params.extra_args` 里恢复：

```text
phase2_local_mm_paths
phase2_image_source_metadata
phase3_local_mm_ready
```

- 最终写入 `request.sampling_params.extra_args`。
- 打出 `engine_input` trace，证明 metadata 已经走到 engine 入口。

## 4. 验证方式

### 4.1 编译验证

```bash
cd /vllm-workspace/vllm-ascend
python3 -m py_compile \
  vllm_ascend/patch/mm_api_opt/*.py \
  vllm_ascend/patch/platform/patch_mm_api_opt.py
```

同步副本也可以编译：

```bash
cd /data/xf/vllm-ascend
python3 -m py_compile \
  vllm_ascend/patch/mm_api_opt/*.py \
  vllm_ascend/patch/platform/patch_mm_api_opt.py
```

### 4.2 启动验证

查看启动是否完成：

```bash
grep -q "Application startup complete" /data/xf/vllm-qwen35.log && echo READY
```

查看模型列表：

```bash
curl -sS http://localhost:8000/v1/models
```

### 4.3 base64 图片请求验证

使用 `/data/xf/dog.jpeg` 构造 base64 请求：

```bash
python3 -c 'import base64,json; img=base64.b64encode(open("/data/xf/dog.jpeg","rb").read()).decode(); req={"model":"Qwen/Qwen3.5-0.8B","messages":[{"role":"user","content":[{"type":"text","text":"图片中有什么？请用中文简短回答。"},{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,"+img}}]}],"max_tokens":128,"temperature":0}; print(json.dumps(req, ensure_ascii=False))' \
  | curl -sS http://localhost:8000/v1/chat/completions \
      -H "Content-Type: application/json" \
      --data-binary @-
```

验证通过时，模型能正常返回图片描述，例如：

```text
图片中有一只白色的小狗，它正欢快地奔跑在网球场地上。
```

## 5. trace 关键字和判断口径

trace 文件：

```text
/tmp/vllm_ascend_mm_api_opt_stage1.jsonl
```

查看关键阶段：

```bash
grep -E '"stage": "(api_fetch_image_source_async|api_parse_image_source_async|renderer_paths_async|renderer_process_tokens_async|chat_request_queue|chat_sampling_params|engine_input)"' \
  /tmp/vllm_ascend_mm_api_opt_stage1.jsonl
```

当前验证通过时，trace 中应该能看到这些 stage：

```text
api_fetch_image_source_async
api_parse_image_source_async
renderer_paths_async
renderer_process_tokens_async
chat_request_queue
chat_sampling_params
engine_input
```

最关键的是下面这些字段不能是空链路：

```text
renderer_paths_async.image_source_metadata
renderer_process_tokens_async.image_source_metadata
chat_request_queue.source_metadata_queue
chat_sampling_params.phase2_image_source_metadata
engine_input.image_source_metadata
```

已经验证通过的一次摘要如下：

```text
STAGE renderer_paths_async
  image_source_metadata {'image': [{'image_url': '<url>', 'local_path': None, 'media_mode': 'base64', ...}]}
  local_mm_paths None
  phase3_local_mm_ready False

STAGE renderer_process_tokens_async
  image_source_metadata {'image': [{'image_url': '<url>', 'local_path': None, 'media_mode': 'base64', ...}]}
  local_mm_paths None
  phase3_local_mm_ready False

STAGE chat_request_queue
  queue [None]
  source_metadata_queue [{'image': [{'image_url': '<url>', 'local_path': None, 'media_mode': 'base64', ...}]}]
  phase3_local_mm_ready_queue [False]

STAGE chat_sampling_params
  phase2_local_mm_paths None
  phase2_image_source_metadata {'image': [{'image_url': '<url>', 'local_path': None, 'media_mode': 'base64', ...}]}
  phase3_local_mm_ready False

STAGE engine_input
  image_source_metadata {'image': [{'image_url': '<url>', 'local_path': None, 'media_mode': 'base64', ...}]}
  local_mm_paths None
  phase3_local_mm_ready False
```

这个结果表示：

- `base64` 来源已被识别。
- source metadata 已经从 API server renderer 进入 `engine_input`。
- 当前请求不是 local path，所以 `local_mm_paths` 是 `None`。
- 当前请求不是 worker direct encode ready，所以 `phase3_local_mm_ready` 是 `False`，这是符合预期的。

## 6. vLLM 日志关键字

服务日志：

```text
/data/xf/vllm-qwen35.log
```

错误扫描：

```bash
grep -E "Traceback|ERROR|TypeError|Exception|Chat template warmup failed|mm_api_opt" \
  /data/xf/vllm-qwen35.log | tail -n 120
```

当前验证时该扫描没有发现 patch 相关错误。

注意：下面这种 warning 和本 patch 无关，可以忽略：

```text
Could not download quant_model_description.json
Entry Not Found for url: ... quant_model_description.json
```

这是 vLLM Ascend 对量化描述文件的探测。

## 7. 已验证命令清单

停止旧服务：

```bash
pgrep -af "vllm serve Qwen/Qwen3.5-0.8B" | awk '{print $1}' | xargs -r kill -2
```

如果 EngineCore 没退出，再按 PID 发送一次 SIGINT：

```bash
kill -2 <api_server_pid> <engine_core_pid>
```

查看进程：

```bash
pgrep -af "vllm serve Qwen/Qwen3.5-0.8B|VLLM::EngineCore"
```

查看 NPU：

```bash
npu-smi info
```

查看 trace 摘要时，为避免打印完整 base64，可以用 Python 脚本只输出关键字段：

```bash
python3 -c 'import json; p="/tmp/vllm_ascend_mm_api_opt_stage1.jsonl"; lines=open(p).read().splitlines();
for line in lines[-20:]:
    obj=json.loads(line); stage=obj.get("stage"); print("STAGE", stage)
    for key in ("queue","source_metadata_queue","phase2_local_mm_paths","phase2_image_source_metadata","image_source_metadata","local_mm_paths","phase3_local_mm_ready","phase3_local_mm_ready_queue"):
        if key not in obj: continue
        val=obj[key]
        def scrub(v):
            if isinstance(v, dict):
                return {kk:("<url>" if kk=="image_url" and vv else scrub(vv)) for kk,vv in v.items()}
            if isinstance(v, list): return [scrub(x) for x in v]
            return v
        print(" ", key, scrub(val))'
```

## 8. 当前阶段边界

当前已完成：

- 图片 source identity 捕获。
- base64 source metadata 识别。
- renderer async 路径 metadata 回写。
- OpenAI chat request 队列传递。
- `sampling_params.extra_args` 写入。
- `InputProcessor.process_inputs` 处 engine input trace。
- base64 图片请求功能 smoke。

当前未完成：

- worker 侧读取 `phase2_image_source_metadata`。
- worker 侧 direct encode。
- worker 侧跳过 API server 图片 decode / preprocess。
- HTTP cache，即原工程 phase4。
- 性能 benchmark 收益验证。

因此当前版本是 phase3 direct encode 的前置链路，不是性能优化最终版。

## 9. 下一步建议

下一步应该做 `phase3 worker dry-run trace`，而不是直接上真正 direct encode。

建议顺序：

1. 在 `vllm_ascend/patch/worker/` 下新增 worker patch，例如：

```text
vllm_ascend/patch/worker/patch_mm_api_opt.py
```

2. 在 worker patch 中只读取 `sampling_params.extra_args` 或 worker 可见的 request metadata，先打印 trace，不改变执行行为。

3. 目标 trace：

```text
worker_mm_api_opt_seen
```

其中应该能看到：

```text
phase2_image_source_metadata
phase2_local_mm_paths
phase3_local_mm_ready
```

4. dry-run 验证通过后，再考虑真正接入 direct encode。

真正 direct encode 时需要优先 patch Ascend 的 model runner 路径，而不是只看 GPU runner。当前环境里日志类名会出现 `gpu_model_runner.py`，但实际设备是 Ascend/NPU，这是 vLLM 内部命名遗留，不能据此误判成 CUDA 环境。

---

# 性能测试方法：10k 文本 + 13 图多模态理解

记录时间：2026-06-29

这一节记录的是后续 benchmark 的正式口径。后面只要再看这个文件，就能知道如何生成数据、如何起服务、如何跑测试、如何读结果。

## 1. 场景定义

每个请求都满足：

- 文本长度约 10k
- 图片数 13 张
- 图片尺寸 288x256
- 同一请求内 13 张图彼此完全不同
- 不同请求之间所有图片完全不同
- 不同请求之间文本完全不同
- 图片输入类型分三种：
  - `local file`
  - `http`
  - `base64`

测试场景分两种：

- 单并发
- 16 并发

每个 transport 都独立跑一遍完整测试：

1. warmup 10 条请求
2. 单并发测试 20 条请求
3. 16 并发测试 64 条请求

## 2. 数据集生成

数据集根目录：

```text
/data/xf/datasets/mm_perf_10k_13img
```

三套互相独立的测试集：

```text
/data/xf/datasets/mm_perf_10k_13img/local_file
/data/xf/datasets/mm_perf_10k_13img/http
/data/xf/datasets/mm_perf_10k_13img/base64
```

每套都包含：

```text
images_manifest.jsonl
requests.jsonl
```

每套图片数量：

- 1500 张

每套请求数量：

- 94 条
  - warmup 10
  - single 20
  - concurrency16 64

每套图片使用量：

- 实际使用 1222 张
- 余量 278 张

生成脚本：

```text
/data/xf/generate_mm_perf_dataset.py
```

生成命令：

```bash
python3 /data/xf/generate_mm_perf_dataset.py \
  --out /data/xf/datasets/mm_perf_10k_13img
```

校验点：

- 目录下不能缺 transport
- 每套必须有 `requests.jsonl`
- 每套必须有 `images_manifest.jsonl`
- 1500 张图片都要生成成功
- `dataset_summary.json` 必须记录三套 transport 的 request/image 数量

## 3. benchmark 脚本

脚本路径：

```text
/data/xf/mm_perf_benchmark.py
```

这个脚本按 streaming 口径测：

- `TTFT`
- `E2E`
- `TPOT`
- 统计分位数和均值

它支持三种 transport：

- `local_file`
- `http`
- `base64`
- `all`

### 3.1 输入构造

- `local_file`：图片 URL 用 `file://...`
- `http`：脚本本地启动一个静态 HTTP server，对数据集目录做只读暴露
- `base64`：图片直接编码为 `data:image/jpeg;base64,...`

### 3.2 请求节奏

对每个 transport：

- 先 warmup 10 条
- 再单并发顺序发送 20 条
- 再 16 并发发送 64 条

16 并发的定义是：

- 第 1 秒发送 16 条
- 第 2 秒再发送 16 条
- 第 3 秒再发送 16 条
- 第 4 秒再发送 16 条

直到 64 条全部发完。

### 3.3 指标定义

我这里采用的口径是：

- `ttft`
  - 从请求发出到收到第一个 `delta.content` token 的时间
- `e2e`
  - 从请求发出到流结束的时间
- `p50 ttft`
  - 所有有效请求 ttft 的中位数
- `p75 ttft`
  - 所有有效请求 ttft 的 75 分位
- `avg ttft`
  - 所有有效请求 ttft 的平均值
- `avg tpot`
  - 从第一个 token 到最后一个 token 的平均每 token 时间
- `e2e`
  - 平均端到端耗时

### 3.4 成功请求口径

- warmup 不计入最终结果
- 失败请求会单独记录错误，但不会混入汇总指标

### 3.5 benchmark 命令

示例：

```bash
python3 /data/xf/mm_perf_benchmark.py \
  --dataset-root /data/xf/datasets/mm_perf_10k_13img \
  --transport all \
  --host http://127.0.0.1:8000 \
  --model Qwen/Qwen3.5-0.8B \
  --tokenizer Qwen/Qwen3.5-0.8B
```

如果只想跑单一 transport：

```bash
python3 /data/xf/mm_perf_benchmark.py \
  --dataset-root /data/xf/datasets/mm_perf_10k_13img \
  --transport base64 \
  --host http://127.0.0.1:8000 \
  --model Qwen/Qwen3.5-0.8B \
  --tokenizer Qwen/Qwen3.5-0.8B
```

## 4. benchmark 结果文件

脚本会输出两个文件：

- JSON：完整结果、summary、config
- CSV：逐请求明细

默认落在：

```text
/data/xf/results/mm_perf/
```

文件名会带 tag，例如：

```text
mm_perf_<timestamp>.json
mm_perf_<timestamp>.csv
```

## 5. 如何对比原始代码和优化代码

对比必须保证：

- 同一台机器
- 同一个模型
- 同一套数据集
- 同一套请求节奏
- 同一套 warmup / 测试轮数
- 同一种 transport

需要跑两次：

1. 原始代码
   - 不设置 `VLLM_ASCEND_MM_API_OPT_PHASE`
2. 优化代码
   - 设置 `VLLM_ASCEND_MM_API_OPT_PHASE=2`

如果想减少调试干扰，性能测试时不要设置：

```text
VLLM_ASCEND_MM_API_OPT_TRACE_FILE
```

因为 trace 只是调试观测，不应该混入性能比较。

## 6. 当前 benchmark 脚本实现细节

当前脚本里我做了这些事：

- 自动把三种 transport 的图片 URL 构造成对应格式
- 自动起本地 HTTP server 供 `http` 运输方式使用
- 使用 `requests` 的 `stream=True` 读取 SSE
- 取第一段 `delta.content` 的时间作为 `TTFT`
- 取最后一段 token 的时间作为 `E2E`
- 汇总输出：
  - `mean`
  - `p50`
  - `p75`
  - `min`
  - `max`

## 7. 我对这套口径的理解

我现在对你的要求是这样理解的：

- 不能再拿单图小测试代替正式 benchmark
- 必须用 10k 文本 + 13 图的重请求
- 三种输入 transport 要分开测
- 每种 transport 的数据集都必须独立
- 要分别看单并发和 16 并发的表现
- 关键指标关注 `ttft`、`tpot`、`e2e`
- `p50/p75/mean` 都要有

如果后面你要我继续跑正式性能对比，我会严格按这一节的口径执行。


# 阶段性成果记录：vllm_ascend phase2=2 落地和性能复测

本节记录 2026-06-30 这次实际落地到 `vllm_ascend` 的修改点、启动方式和可复现的性能结果。后续只看这一节，也能复现当前 `phase2=2` 的功能和 avg TTFT 收益。

## 1. 修改代码路径

实际运行目录：

```text
/vllm-workspace/vllm-ascend
```

同步备份目录：

```text
/data/xf/vllm-ascend
```

本阶段没有修改 `vllm` 源码，只在 `vllm_ascend` 内做 runtime patch。

修改/新增文件：

| 文件 | 类型 | 作用 |
|---|---|---|
| `vllm_ascend/patch/platform/__init__.py` | 修改 | 当 `VLLM_ASCEND_MM_API_OPT_PHASE != 0` 时加载 `patch_mm_api_opt` |
| `vllm_ascend/patch/platform/patch_mm_api_opt.py` | 新增 | 核心 monkey patch，挂接 vLLM 多模态 API server、renderer、OpenAI serving、input processor 路径 |
| `vllm_ascend/patch/mm_api_opt/envs.py` | 新增 | 读取 `VLLM_ASCEND_MM_API_OPT_PHASE` 和 `VLLM_ASCEND_MM_API_OPT_TRACE_FILE` |
| `vllm_ascend/patch/mm_api_opt/source.py` | 新增 | 识别 local file、http、base64 三类图片来源，并生成稳定 `media_uuid` / `source_key` |
| `vllm_ascend/patch/mm_api_opt/mm_utils.py` | 新增 | 从 `multi_modal_data` 抽取、规范化 `phase2_local_mm_paths` 和 `phase2_image_source_metadata` |
| `vllm_ascend/patch/mm_api_opt/trace.py` | 新增 | 可选 JSONL trace，用于验证 metadata 是否从 API server 传到 engine input |
| `vllm_ascend/patch/mm_api_opt/__init__.py` | 新增 | patch 包初始化说明 |

非逻辑代码目录：

```text
csrc/build_out/
```

这是构建产物/临时目录，不属于本阶段 phase2 patch 逻辑。

## 2. 关键 patch 点

`vllm_ascend/patch/platform/__init__.py` 增加入口：

```python
if os.getenv("VLLM_ASCEND_MM_API_OPT_PHASE", "0") != "0":
    import vllm_ascend.patch.platform.patch_mm_api_opt  # noqa
```

`patch_mm_api_opt.py` 内部挂接的 vLLM 路径：

| patch 点 | 作用 |
|---|---|
| `ImageMediaIO.load_file` | local file 图片加载时附加本地路径和稳定 UUID |
| `MultiModalContentParser.parse_image` | API 解析 image_url 时识别图片来源 |
| `AsyncMultiModalContentParser._image_with_uuid_async` | 异步图片解析时附加 source metadata |
| `MediaConnector.fetch_image` / `fetch_image_async` | http/base64 图片 fetch 后附加 source metadata |
| `HfRenderer.render_messages` / `render_messages_async` | renderer 阶段把图片来源 metadata 写入 prompt |
| `BaseRenderer._process_tokens` / `_process_tokens_async` | token 处理后继续携带 metadata |
| `OpenAIServingChat.render_chat_request` | OpenAI chat 请求阶段收集每个 prompt 的图片路径/source 信息 |
| `ChatCompletionRequest.to_sampling_params` | 把 metadata 放进 `vllm_xargs` / sampling params |
| `InputProcessor.process_inputs` | engine input 阶段写入 `sampling_params.extra_args` |

最终会透传这些字段：

```text
phase2_local_mm_paths
phase2_image_source_metadata
phase3_local_mm_ready
```

本阶段的核心收益来自 API server 侧多模态图片来源识别和 metadata 透传链路打通。当前仍不是完整 phase3 direct encode worker 实现。

## 3. 启动方式

开启 phase2：

```bash
export VLLM_ASCEND_MM_API_OPT_PHASE=2
export VLLM_ASCEND_MM_API_OPT_TRACE_FILE=/dev/null
```

正式性能测试建议把 trace 指到 `/dev/null`，避免 trace 文件写入干扰性能。

启动服务命令：

```bash
rm -f /data/xf/vllm-qwen35.log
cd /data
setsid -f bash -lc "export VLLM_ASCEND_MM_API_OPT_PHASE=2; \
  export VLLM_ASCEND_MM_API_OPT_TRACE_FILE=/dev/null; \
  exec vllm serve Qwen/Qwen3.5-0.8B \
    --allowed-local-media-path /data/xf/datasets/mm_perf_10k_13img \
    > /data/xf/vllm-qwen35.log 2>&1 < /dev/null"
```

必须在服务启动前设置 `VLLM_ASCEND_MM_API_OPT_PHASE=2`。如果启动后再设置，当前服务进程不会生效。

等待服务 ready：

```bash
grep -E "Application startup complete|Starting vLLM server|Multi-modal warmup completed|Readonly multi-modal warmup completed|ERROR|Traceback|Exception" /data/xf/vllm-qwen35.log
```

必须看到：

```text
Application startup complete.
```

再开始 benchmark。

## 4. 性能复测命令

phase2 关闭基线结果文件：

```text
/data/xf/results/mm_perf/mm_perf_phase2_off.json
/data/xf/results/mm_perf/mm_perf_phase2_off.csv
```

phase2=2 开启复测结果文件：

```text
/data/xf/results/mm_perf/mm_perf_phase2_on_rerun.json
/data/xf/results/mm_perf/mm_perf_phase2_on_rerun.csv
```

开启 phase2=2 后的完整 benchmark 命令：

```bash
python3 /data/xf/mm_perf_benchmark.py \
  --dataset-root /data/xf/datasets/mm_perf_10k_13img \
  --host http://127.0.0.1:8000 \
  --model Qwen/Qwen3.5-0.8B \
  --transport all \
  --output-dir /data/xf/results/mm_perf \
  --tag phase2_on_rerun \
  --max-tokens 128 \
  --temperature 0 \
  --timeout 1800 \
  --tokenizer Qwen/Qwen3.5-0.8B
```

本次复测三类图片输入、两类并发场景全部成功：

| 图片类型 | 单并发成功/失败 | 16 并发成功/失败 |
|---|---:|---:|
| local_file | 20/0 | 64/0 |
| http | 20/0 | 64/0 |
| base64 | 20/0 | 64/0 |

## 5. avg TTFT 对比结果

测试口径：

- 每请求 `10k` 文本 + `13` 张图片
- 图片尺寸 `288*256`
- 三类图片输入：`local_file`、`http`、`base64`
- 每类输入先 warmup 10 条
- 单并发测 20 条
- 16 并发测 64 条，按每秒发 16 条的节奏发 4 波
- 表中负数表示 phase2=2 更快

| 图片类型 | 并发 | phase2 关闭 avg TTFT | phase2=2 开启 avg TTFT | 变化 | 变化比例 |
|---|---|---:|---:|---:|---:|
| local_file | 单并发 | 338.69 ms | 277.45 ms | -61.24 ms | -18.1% |
| local_file | 16 并发 | 8047.10 ms | 7950.02 ms | -97.08 ms | -1.2% |
| http | 单并发 | 1057.55 ms | 1113.48 ms | +55.93 ms | +5.3% |
| http | 16 并发 | 11279.88 ms | 10103.00 ms | -1176.88 ms | -10.4% |
| base64 | 单并发 | 348.54 ms | 340.66 ms | -7.87 ms | -2.3% |
| base64 | 16 并发 | 10501.57 ms | 9449.79 ms | -1051.77 ms | -10.0% |

## 6. 结论

本阶段 `phase2=2` 已经能稳定跑通三种图片输入和两种并发场景。avg TTFT 的主要收益体现在高并发下的 `http` 和 `base64`：

- `http` 16 并发 avg TTFT：降低 `1176.88 ms`，约 `10.4%`
- `base64` 16 并发 avg TTFT：降低 `1051.77 ms`，约 `10.0%`
- `local_file` 单并发 avg TTFT：降低 `61.24 ms`，约 `18.1%`

需要注意：

- `http` 单并发本次 avg TTFT 有 `+5.3%` 回退。
- `local_file` 16 并发基本持平，收益不明显。
- 当前阶段是 API server 侧 phase2 metadata 透传优化，不是完整 worker direct encode。


## 9. API server 侧耗时对比方法

当我不想看端到端 TTFT，只想看 API server 自身耗时时，使用下面这套方法。

### 9.1 目的

只对比 `create_chat_completion` 这一段在 API server 内部的耗时，包含：

- 请求解析
- `render_chat_request`
- `to_sampling_params`
- `process_inputs`
- `pyinstrument` 采样到的 handler 内部调用栈

不把 worker 推理时间算进去。

### 9.2 开关

启动服务前设置：

```bash
export VLLM_ASCEND_MM_API_OPT_PHASE=0   # 基线
# 或
export VLLM_ASCEND_MM_API_OPT_PHASE=3   # phase3
export VLLM_ASCEND_MM_API_OPT_API_PROFILE_DIR=/data/xf/results/api_profile/baseline
export VLLM_ASCEND_MM_API_OPT_TRACE_FILE=/data/xf/results/api_profile/baseline.trace.jsonl
```

说明：

- `VLLM_ASCEND_MM_API_OPT_PHASE` 控制是否启用 phase3 逻辑
- `VLLM_ASCEND_MM_API_OPT_API_PROFILE_DIR` 只控制 API server profiling 输出
- 只要设置了 `API_PROFILE_DIR`，baseline 和 phase3 都会写同样口径的 JSONL 和 HTML

### 9.3 采集内容

每个请求会生成：

- `api_profile.jsonl`：每次请求的墙钟耗时
- `create_chat_completion-*.html`：`pyinstrument` 的异步火焰图 HTML

`api_profile.jsonl` 中的关键字段：

- `stage=create_chat_completion`
- `request_id`
- `duration_ms`

### 9.4 对比口径

对比时只看 `duration_ms` 的统计值：

- 平均值
- P50
- P75

如果需要更细一点，可以再看 HTML 里时间主要落在哪些调用上。

### 9.5 验证方法

1. 先用 baseline 启服务，打 1 个多模态请求。
2. 再用 phase3 启服务，打同样的请求。
3. 对比两个目录下的 `api_profile.jsonl`。
4. 若 phase3 的 `duration_ms` 下降，说明 API server 这一段有收益；若没有下降，说明优化主要发生在 worker 侧，或者 API server 仍然有同等开销。

### 9.6 注意点

- 这套方法只看 API server，不代表端到端 TTFT 一定下降。
- 如果请求内容是 `local file`、`http`、`base64` 三种不同 transport，最好分别采集，因为 API server 上的热点不同。
- `pyinstrument` 会引入一点额外开销，所以 baseline 和 phase3 必须都开同样的 profiling 开关，保证对比公平。
