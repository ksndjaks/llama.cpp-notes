#!/usr/bin/env python3
"""
Prompt Cache (Prefix Caching) 验证脚本：
连续发送两次共享超长 System Prompt、但末尾问题不同的请求，
对比首字延迟 (TTFT) 以及服务端返回的 cache_n / prompt_n / prompt_ms。
"""

import argparse
import json
import time
import urllib.request

NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))

# 构造一段约 1500+ tokens 的重复性 System Prompt，放大 Prefill 耗时差异
LONG_SYSTEM_PROMPT = (
    "你是一个资深的 AI 基础设施与分布式系统架构师。以下是系统背景规范与术语表：\n"
    + "\n".join(
        f"[规范条目 {i:03d}] 在大模型推理服务中，Prefill 阶段属于计算密集型操作，"
        f"而 Decode 阶段受限于显存带宽；KV Cache 通过缓存历史注意力键值对避免重复计算。"
        for i in range(1, 61)
    )
)


def run_once(url: str, user_question: str, cache_prompt: bool) -> None:
    payload = {
        "model": "local-model",
        "messages": [
            {"role": "system", "content": LONG_SYSTEM_PROMPT},
            {"role": "user", "content": user_question},
        ],
        "max_tokens": 64,
        "temperature": 0.0,
        "cache_prompt": cache_prompt,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    t0 = time.perf_counter()
    ttft = 0.0
    first_seen = False
    timings = {}

    with NO_PROXY_OPENER.open(req, timeout=300) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            event = json.loads(data_str)
            if "timings" in event:
                timings = event["timings"]
            choices = event.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                if (delta.get("content") or delta.get("reasoning_content")) and not first_seen:
                    ttft = time.perf_counter() - t0
                    first_seen = True

    total = time.perf_counter() - t0
    print(f"  问题: {user_question}")
    print(f"  客户端观测 -> TTFT: {ttft:.3f}s | 总耗时: {total:.3f}s")
    if timings:
        print(
            f"  服务端 timings -> cache_n={timings.get('cache_n', 'N/A')}, "
            f"prompt_n={timings.get('prompt_n', 'N/A')}, "
            f"prompt_ms={timings.get('prompt_ms', 'N/A')}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="llama-server Prefix Cache 验证脚本")
    parser.add_argument(
        "--url",
        default="http://127.0.0.1:8080/v1/chat/completions",
        help="llama-server 接口地址",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="传此参数则关闭 cache_prompt，作为对照组",
    )
    args = parser.parse_args()
    use_cache = not args.no_cache

    print(f"=== Prefix Cache 实验 (cache_prompt={use_cache}) ===")
    print("[第 1 次请求: 冷启动，需完整计算 System Prompt 的 KV Cache]")
    run_once(args.url, "请用一句话总结 Prefill 和 Decode 的区别。", use_cache)

    print("\n[第 2 次请求: 相同 System Prompt + 新问题，预期复用前缀 KV Cache]")
    run_once(args.url, "请用一句话解释为什么需要 KV Cache。", use_cache)


if __name__ == "__main__":
    main()
