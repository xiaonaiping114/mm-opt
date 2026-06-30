# vLLM Ascend 服务启动和图片请求测试

## 1. 启动服务

```bash
cd /data

setsid -f bash -lc "cd /data && exec vllm serve Qwen/Qwen3.5-0.8B > /data/xf/vllm-qwen35.log 2>&1 < /dev/null"
```

查看进程：

```bash
pgrep -af "vllm serve Qwen/Qwen3.5-0.8B"
```

查看日志：

```bash
tail -f /data/xf/vllm-qwen35.log
```

日志中出现类似内容表示服务启动完成：

```text
Starting vLLM server on http://0.0.0.0:8000
Application startup complete.
```

## 2. 检查服务

```bash
curl -sS http://localhost:8000/v1/models | python3 -m json.tool
```

能看到 `Qwen/Qwen3.5-0.8B` 表示服务可访问。

## 3. 发送图片请求

使用 `/data/xf/dog.jpeg` 测试图片问答：

```bash
python3 -c 'import base64,json; img=base64.b64encode(open("/data/xf/dog.jpeg","rb").read()).decode(); req={"model":"Qwen/Qwen3.5-0.8B","messages":[{"role":"user","content":[{"type":"text","text":"图片中有什么？请用中文简短回答。"},{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,"+img}}]}],"max_tokens":128,"temperature":0}; print(json.dumps(req, ensure_ascii=False))' \
  | curl -sS http://localhost:8000/v1/chat/completions \
      -H "Content-Type: application/json" \
      --data-binary @- \
  | python3 -m json.tool
```

返回 `choices[0].message.content` 表示图片请求成功。

## 4. 停止服务

先查 PID：

```bash
pgrep -af "vllm serve Qwen/Qwen3.5-0.8B"
```

优雅停止：

```bash
kill -2 <PID>
```

确认 NPU 已释放：

```bash
npu-smi info
```

## 5. 权重位置

当前模型权重缓存目录：

```bash
/data/huggingface_home/hub/models--Qwen--Qwen3.5-0.8B
```

确认权重目录：

```bash
ls -la /data/huggingface_home/hub/models--Qwen--Qwen3.5-0.8B
```

相关环境变量：

```bash
HF_HOME=/data/huggingface_home
HF_HUB_CACHE=/data/huggingface_home/hub
```

## 6. 依赖版本

当前 Python 环境实际使用 editable 源码安装：

| 组件 | 版本 | Git tag | Commit ID | 源码路径 |
|---|---|---|---|---|
| vllm | 0.21.0+empty | v0.21.0 | ad7125a431e176d4161099480a66f0169609a690 | /vllm-workspace/vllm |
| vllm_ascend | 0.21.0rc1 | v0.21.0rc1 | 80610e4438dba05011b05f89fc45d91e96992671 | /vllm-workspace/vllm-ascend |

查看版本：

```bash
python3 -m pip show vllm vllm-ascend
```

查看 commit：

```bash
git -C /vllm-workspace/vllm rev-parse HEAD
git -C /vllm-workspace/vllm-ascend rev-parse HEAD
```
