#!/usr/bin/env python3
"""Benchmark 10k text + 13 image multimodal understanding workload.

Per transport:
- warmup: 10 sequential requests, not included in measured summary
- single concurrency: 20 sequential requests
- 16 concurrency: 64 requests sent in 4 waves of 16, one wave per second

Metrics:
- average ttft
- P50 ttft
- P75 ttft
- average tpot
- end-to-end latency per request
- phase wall-clock time
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import math
import os
import statistics
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import quote

import requests

try:
    from transformers import AutoTokenizer
except Exception:  # pragma: no cover
    AutoTokenizer = None

TRANSPORTS = ("local_file", "http", "base64")


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * p
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return ordered[lo]
    weight = rank - lo
    return ordered[lo] * (1 - weight) + ordered[hi] * weight


def summarize(values: list[float]) -> dict[str, float]:
    return {
        "mean": statistics.mean(values) if values else 0.0,
        "p50": percentile(values, 0.50),
        "p75": percentile(values, 0.75),
        "min": min(values) if values else 0.0,
        "max": max(values) if values else 0.0,
    }


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    items = []
    with path.open("r", encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


class DatasetHttpServer:
    def __init__(self, root: Path, host: str, port: int):
        self.root = root
        self.host = host
        self.port = port
        self.httpd: ThreadingHTTPServer | None = None
        self.thread: threading.Thread | None = None

    def start(self) -> str:
        handler = partial(SimpleHTTPRequestHandler, directory=str(self.root))
        self.httpd = ThreadingHTTPServer((self.host, self.port), handler)
        actual_port = self.httpd.server_address[1]
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.thread.start()
        return f"http://{self.host}:{actual_port}"

    def stop(self) -> None:
        if self.httpd is not None:
            self.httpd.shutdown()
            self.httpd.server_close()


class BenchmarkRunner:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.dataset_root = Path(args.dataset_root).resolve()
        self.session = requests.Session()
        self.tokenizer = None
        if args.tokenizer and AutoTokenizer is not None:
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
            except Exception as exc:
                print(f"WARN tokenizer load failed, fallback to char-count tpot: {exc}", file=sys.stderr, flush=True)
        self.http_server: DatasetHttpServer | None = None
        self.http_base_url = args.http_base_url

    def ensure_http_server(self) -> None:
        if self.http_base_url:
            return
        self.http_server = DatasetHttpServer(self.dataset_root, self.args.http_host, self.args.http_port)
        self.http_base_url = self.http_server.start()
        print(f"HTTP dataset server: {self.http_base_url} -> {self.dataset_root}", flush=True)

    def close(self) -> None:
        if self.http_server is not None:
            self.http_server.stop()

    def image_url(self, transport: str, rel_path: str) -> str:
        path = self.dataset_root / rel_path
        if transport == "local_file":
            return path.resolve().as_uri()
        if transport == "http":
            assert self.http_base_url is not None
            return self.http_base_url.rstrip("/") + "/" + quote(rel_path)
        if transport == "base64":
            encoded = base64.b64encode(path.read_bytes()).decode("ascii")
            return "data:image/jpeg;base64," + encoded
        raise ValueError(f"unknown transport: {transport}")

    def build_payload(self, request_spec: dict[str, Any]) -> dict[str, Any]:
        transport = request_spec["transport"]
        content = [{"type": "text", "text": request_spec["text"]}]
        for rel in request_spec["images"]:
            content.append({"type": "image_url", "image_url": {"url": self.image_url(transport, rel)}})
        return {
            "model": self.args.model,
            "messages": [{"role": "user", "content": content}],
            "max_tokens": self.args.max_tokens,
            "temperature": self.args.temperature,
            "stream": True,
            "stream_options": {"include_usage": True},
        }

    def completion_token_count(self, text: str, usage_tokens: int | None) -> int:
        if usage_tokens and usage_tokens > 0:
            return usage_tokens
        if self.tokenizer is not None:
            return len(self.tokenizer.encode(text, add_special_tokens=False))
        # Fallback: coarse but deterministic. Prefer usage/tokenizer for real reports.
        return max(1, len(text))

    def send_one(self, request_spec: dict[str, Any], phase: str) -> dict[str, Any]:
        payload = self.build_payload(request_spec)
        start = time.perf_counter()
        first_token_at = None
        last_token_at = None
        content_parts: list[str] = []
        final_usage: dict[str, Any] = {}
        status_code = None
        error = None
        try:
            with self.session.post(
                self.args.host.rstrip("/") + "/v1/chat/completions",
                json=payload,
                stream=True,
                timeout=self.args.timeout,
            ) as resp:
                status_code = resp.status_code
                resp.raise_for_status()
                for raw_line in resp.iter_lines(decode_unicode=True):
                    if not raw_line or not raw_line.startswith("data: "):
                        continue
                    data_str = raw_line[6:]
                    if data_str == "[DONE]":
                        break
                    data = json.loads(data_str)
                    if data.get("usage"):
                        final_usage = data["usage"]
                    choices = data.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    piece = delta.get("content") or ""
                    if piece:
                        now = time.perf_counter()
                        if first_token_at is None:
                            first_token_at = now
                        last_token_at = now
                        content_parts.append(piece)
        except Exception as exc:  # keep benchmark running and expose failed rows
            error = repr(exc)
        end = time.perf_counter()
        if first_token_at is None:
            first_token_at = end
        if last_token_at is None:
            last_token_at = end
        text = "".join(content_parts)
        completion_tokens = self.completion_token_count(
            text,
            int(final_usage.get("completion_tokens") or 0) if final_usage else None,
        )
        ttft_ms = (first_token_at - start) * 1000.0
        e2e_ms = (end - start) * 1000.0
        tpot_ms = ((last_token_at - first_token_at) * 1000.0 / max(completion_tokens - 1, 1))
        return {
            "phase": phase,
            "transport": request_spec["transport"],
            "request_id": request_spec["request_id"],
            "split": request_spec["split"],
            "split_index": request_spec["split_index"],
            "status_code": status_code,
            "error": error,
            "ttft_ms": ttft_ms,
            "e2e_ms": e2e_ms,
            "tpot_ms": tpot_ms,
            "prompt_tokens": int(final_usage.get("prompt_tokens") or 0) if final_usage else 0,
            "completion_tokens": completion_tokens,
            "response_chars": len(text),
            "image_count": len(request_spec["images"]),
            "text_chars": len(request_spec["text"]),
        }

    def run_warmup(self, specs: list[dict[str, Any]]) -> list[dict[str, Any]]:
        print(f"Warmup: {len(specs)} sequential requests", flush=True)
        rows = []
        for idx, spec in enumerate(specs):
            row = self.send_one(spec, "warmup")
            rows.append(row)
            print(
                f"  warmup {idx+1}/{len(specs)} req={spec['request_id']} "
                f"ttft={row['ttft_ms']:.2f}ms e2e={row['e2e_ms']:.2f}ms err={row['error']}",
                flush=True,
            )
        return rows

    def run_single(self, specs: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], float]:
        print(f"Single concurrency: {len(specs)} sequential measured requests", flush=True)
        rows = []
        start = time.perf_counter()
        for idx, spec in enumerate(specs):
            row = self.send_one(spec, "single")
            rows.append(row)
            print(
                f"  single {idx+1}/{len(specs)} req={spec['request_id']} "
                f"ttft={row['ttft_ms']:.2f}ms e2e={row['e2e_ms']:.2f}ms tpot={row['tpot_ms']:.4f}ms err={row['error']}",
                flush=True,
            )
        wall_ms = (time.perf_counter() - start) * 1000.0
        return rows, wall_ms

    def run_concurrency16(self, specs: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], float]:
        print("16 concurrency: 64 requests, 16 launched per second", flush=True)
        rows = []
        start = time.perf_counter()
        with ThreadPoolExecutor(max_workers=self.args.concurrent_workers) as pool:
            futures = []
            for wave_start in range(0, len(specs), 16):
                wave = specs[wave_start: wave_start + 16]
                print(f"  launch wave {wave_start//16 + 1}: {len(wave)} requests", flush=True)
                for spec in wave:
                    futures.append(pool.submit(self.send_one, spec, "concurrency16"))
                if wave_start + 16 < len(specs):
                    target = start + ((wave_start // 16) + 1) * self.args.wave_interval_sec
                    sleep_s = target - time.perf_counter()
                    if sleep_s > 0:
                        time.sleep(sleep_s)
            for idx, fut in enumerate(as_completed(futures), 1):
                row = fut.result()
                rows.append(row)
                print(
                    f"  done {idx}/{len(futures)} req={row['request_id']} "
                    f"ttft={row['ttft_ms']:.2f}ms e2e={row['e2e_ms']:.2f}ms tpot={row['tpot_ms']:.4f}ms err={row['error']}",
                    flush=True,
                )
        wall_ms = (time.perf_counter() - start) * 1000.0
        rows.sort(key=lambda r: r["request_id"])
        return rows, wall_ms

    def summarize_phase(self, rows: list[dict[str, Any]], wall_ms: float) -> dict[str, Any]:
        ok = [r for r in rows if not r.get("error")]
        return {
            "count": len(rows),
            "success_count": len(ok),
            "error_count": len(rows) - len(ok),
            "wall_ms": wall_ms,
            "ttft_ms": summarize([r["ttft_ms"] for r in ok]),
            "tpot_ms": summarize([r["tpot_ms"] for r in ok]),
            "e2e_ms": summarize([r["e2e_ms"] for r in ok]),
        }

    def run_transport(self, transport: str) -> dict[str, Any]:
        if transport == "http":
            self.ensure_http_server()
        specs = load_jsonl(self.dataset_root / transport / "requests.jsonl")
        warmup = [s for s in specs if s["split"] == "warmup"]
        single = [s for s in specs if s["split"] == "single"]
        concurrent = [s for s in specs if s["split"] == "concurrency16"]
        print(f"\n=== Transport: {transport} ===", flush=True)
        warmup_rows = self.run_warmup(warmup)
        single_rows, single_wall = self.run_single(single)
        concurrent_rows, concurrent_wall = self.run_concurrency16(concurrent)
        return {
            "transport": transport,
            "warmup_rows": warmup_rows,
            "single_rows": single_rows,
            "concurrency16_rows": concurrent_rows,
            "summary": {
                "single": self.summarize_phase(single_rows, single_wall),
                "concurrency16": self.summarize_phase(concurrent_rows, concurrent_wall),
            },
        }


def write_csv(path: Path, records: list[dict[str, Any]]) -> None:
    if not records:
        return
    fields = [
        "transport", "phase", "request_id", "split", "split_index", "status_code", "error",
        "ttft_ms", "tpot_ms", "e2e_ms", "prompt_tokens", "completion_tokens",
        "response_chars", "image_count", "text_chars",
    ]
    with path.open("w", encoding="utf-8", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fields)
        writer.writeheader()
        for row in records:
            writer.writerow({k: row.get(k) for k in fields})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", default="/data/xf/datasets/mm_perf_10k_13img")
    parser.add_argument("--host", default=os.environ.get("VLLM_HOST", "http://127.0.0.1:8000"))
    parser.add_argument("--model", default=os.environ.get("VLLM_REQUEST_MODEL", "Qwen/Qwen3.5-0.8B"))
    parser.add_argument("--transport", choices=["all", *TRANSPORTS], default="all")
    parser.add_argument("--output-dir", default="/data/xf/results/mm_perf")
    parser.add_argument("--tag", default=time.strftime("%Y%m%d_%H%M%S"))
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--timeout", type=float, default=1800.0)
    parser.add_argument("--tokenizer", default=os.environ.get("MODEL_DIR", "Qwen/Qwen3.5-0.8B"))
    parser.add_argument("--http-base-url", default=None)
    parser.add_argument("--http-host", default="127.0.0.1")
    parser.add_argument("--http-port", type=int, default=18080)
    parser.add_argument("--wave-interval-sec", type=float, default=1.0)
    parser.add_argument("--concurrent-workers", type=int, default=64)
    args = parser.parse_args()

    transports = TRANSPORTS if args.transport == "all" else (args.transport,)
    out_dir = Path(args.output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    runner = BenchmarkRunner(args)
    started = time.time()
    all_records: list[dict[str, Any]] = []
    results = {
        "config": vars(args),
        "started_at": started,
        "transports": {},
    }
    try:
        for transport in transports:
            result = runner.run_transport(transport)
            results["transports"][transport] = {
                "summary": result["summary"],
            }
            all_records.extend(result["warmup_rows"])
            all_records.extend(result["single_rows"])
            all_records.extend(result["concurrency16_rows"])
    finally:
        runner.close()

    results["ended_at"] = time.time()
    results["total_wall_ms"] = (results["ended_at"] - started) * 1000.0
    json_path = out_dir / f"mm_perf_{args.tag}.json"
    csv_path = out_dir / f"mm_perf_{args.tag}.csv"
    json_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    write_csv(csv_path, all_records)
    print("\n=== Summary ===", flush=True)
    print(json.dumps(results["transports"], ensure_ascii=False, indent=2), flush=True)
    print(f"results_json={json_path}", flush=True)
    print(f"results_csv={csv_path}", flush=True)


if __name__ == "__main__":
    main()
