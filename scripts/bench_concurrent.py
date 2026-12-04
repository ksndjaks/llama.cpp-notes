#!/usr/bin/env python3
"""
llama-server 并发吞吐与延迟压测样例（仅使用 Python 标准库）。
自动绕过系统 http_proxy，支持统计 TTFT、单请求耗时以及整体系统吞吐量 (tokens/s)。
"""

import argparse
import concurrent.futures
import json
import time
import urllib.request
from dataclasses import dataclass

# 显式禁用代理，避免本地请求被 http_proxy/https_proxy 拦截
NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


@dataclass
class RequestResult:
    idx: int
    ok: bool
    ttft_s: float
    total_s: float
    prompt_tokens: int
    completion_tokens: int
    max_tokens: int
    delay_s: float = 0.0
    error: str = ""


def send_one_request(
    idx: int,
    url: str,
    prompt: str,
    max_tokens: int,
    temperature: float,
    delay_s: float = 0.0,
) -> RequestResult:
    """发送单个流式请求并统计 TTFT、总耗时与生成 token 数。"""
    if delay_s > 0:
        time.sleep(delay_s)

    payload = {
        "model": "local-model",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    t_start = time.perf_counter()
    ttft_s = 0.0
    first_token_seen = False
    prompt_tokens = 0
    completion_tokens = 0
    chunk_tokens = 0

    try:
        with NO_PROXY_OPENER.open(req, timeout=300) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break

                event = json.loads(data_str)
                choices = event.get("choices") or []
                if choices:
                    delta = choices[0].get("delta") or {}
                    content = delta.get("content") or delta.get("reasoning_content")
                    if content:
                        if not first_token_seen:
                            ttft_s = time.perf_counter() - t_start
                            first_token_seen = True
                        chunk_tokens += 1

                usage = event.get("usage")
                if usage:
                    prompt_tokens = usage.get("prompt_tokens", prompt_tokens)
                    completion_tokens = usage.get("completion_tokens", completion_tokens)

        total_s = time.perf_counter() - t_start
        if completion_tokens == 0:
            completion_tokens = chunk_tokens
        return RequestResult(
            idx=idx,
            ok=True,
            ttft_s=ttft_s,
            total_s=total_s,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            max_tokens=max_tokens,
            delay_s=delay_s,
        )
    except Exception as exc:
        return RequestResult(
            idx=idx,
            ok=False,
            ttft_s=0.0,
            total_s=time.perf_counter() - t_start,
            prompt_tokens=0,
            completion_tokens=0,
            max_tokens=max_tokens,
            delay_s=delay_s,
            error=str(exc),
        )


def parse_max_tokens_list(raw: str) -> list[int]:
    """解析逗号分隔的 max_tokens 列表。"""
    values = [int(item.strip()) for item in raw.split(",") if item.strip()]
    if not values or any(v <= 0 for v in values):
        raise ValueError("--max-tokens-list 必须是逗号分隔的正整数列表，例如 512,32,32,32")
    return values


def main() -> None:
    parser = argparse.ArgumentParser(description="llama-server 并发压测脚本")
    parser.add_argument(
        "--url",
        default="http://127.0.0.1:8080/v1/chat/completions",
        help="llama-server OpenAI 兼容接口地址",
    )
    parser.add_argument(
        "-c",
        "--concurrency",
        type=int,
        default=None,
        help="并发请求数（默认 4；若指定 --max-tokens-list 且省略 -c，则自动取列表长度）",
    )
    parser.add_argument("--max-tokens", type=int, default=256, help="每个请求最大生成 token 数")
    parser.add_argument(
        "--max-tokens-list",
        default="",
        help="按请求分别指定 max_tokens（逗号分隔，如 512,32,32,32,32,32,32,32；数量不足 -c 时循环复用）",
    )
    parser.add_argument(
        "--stagger",
        type=float,
        default=0.0,
        help="错峰发送间隔（秒），第 i 个请求延迟 i * stagger 秒发出（如 0.02 保证入队顺序，或 0.5 模拟错峰到达）",
    )
    parser.add_argument(
        "--prompt",
        default="请用清晰的条理简述操作系统中虚拟内存与分页机制的工作原理，不少于200字。",
        help="测试用的提示词",
    )
    args = parser.parse_args()

    if args.stagger < 0:
        parser.error("--stagger 不能为负数")

    if args.max_tokens_list:
        try:
            tokens_pattern = parse_max_tokens_list(args.max_tokens_list)
        except ValueError as exc:
            parser.error(str(exc))
        concurrency = args.concurrency if args.concurrency is not None else len(tokens_pattern)
        per_req_max_tokens = [tokens_pattern[i % len(tokens_pattern)] for i in range(concurrency)]
    else:
        concurrency = args.concurrency if args.concurrency is not None else 4
        per_req_max_tokens = [args.max_tokens] * concurrency

    if concurrency <= 0:
        parser.error("--concurrency 必须是正整数")

    tokens_desc = (
        str(per_req_max_tokens)
        if args.max_tokens_list
        else str(args.max_tokens)
    )
    print(
        f"开始并发测试: concurrency={concurrency}, max_tokens={tokens_desc}, "
        f"stagger={args.stagger:.3f}s"
    )
    t_wall_start = time.perf_counter()

    results: list[RequestResult] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [
            pool.submit(
                send_one_request,
                i,
                args.url,
                args.prompt,
                per_req_max_tokens[i],
                0.7,
                i * args.stagger,
            )
            for i in range(concurrency)
        ]
        for fut in concurrent.futures.as_completed(futures):
            results.append(fut.result())

    wall_s = time.perf_counter() - t_wall_start
    results.sort(key=lambda r: r.idx)

    ok_results = [r for r in results if r.ok]
    for r in results:
        delay_tag = f" | 发出=+{r.delay_s:.2f}s" if args.stagger > 0 else ""
        if r.ok:
            speed = r.completion_tokens / r.total_s if r.total_s > 0 else 0.0
            print(
                f"  [req {r.idx:02d}]{delay_tag} TTFT={r.ttft_s:.3f}s | 总耗时={r.total_s:.3f}s | "
                f"生成={r.completion_tokens}/{r.max_tokens} tok | 单路={speed:.2f} tok/s"
            )
        else:
            print(f"  [req {r.idx:02d}]{delay_tag} FAILED: {r.error}")

    if ok_results:
        total_out = sum(r.completion_tokens for r in ok_results)
        avg_ttft = sum(r.ttft_s for r in ok_results) / len(ok_results)
        avg_lat = sum(r.total_s for r in ok_results) / len(ok_results)
        sys_throughput = total_out / wall_s
        print("-" * 65)
        print(
            f"汇总 ({len(ok_results)}/{concurrency} 成功): "
            f"墙钟总耗时={wall_s:.3f}s | 平均TTFT={avg_ttft:.3f}s | 平均延迟={avg_lat:.3f}s"
        )
        print(f"总输出={total_out} tokens | 系统总吞吐={sys_throughput:.2f} tok/s")


if __name__ == "__main__":
    main()
