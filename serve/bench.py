"""同時に送る件数を変えて、TensorRT-LLM のサーバーの速さを測る。

  python bench.py --concurrency 1 2 4 8

TTFT: 最初の文字が届くまでの時間。TPOT: その後の1トークンあたりの時間。
"""
import argparse
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

TEXTS = ["ただいま。今日は疲れたよ。", "おすすめの本を紹介して。", "雨の日の過ごし方を教えて。", "好きな季節とその理由は？"]


def call(url, i, tokens):
    body = {"model": "/model", "temperature": 0, "max_tokens": tokens, "ignore_eos": True, "stream": True,
            "stream_options": {"include_usage": True},
            "messages": [{"role": "user", "content": TEXTS[i % len(TEXTS)]}],
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    start, first, count = time.perf_counter(), None, None
    with urllib.request.urlopen(req, timeout=600) as res:
        for line in res:
            if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                continue
            d = json.loads(line[5:])
            if "error" in d:
                raise RuntimeError(d["error"])
            if first is None and d.get("choices") and d["choices"][0]["delta"].get("content"):
                first = time.perf_counter()
            if d.get("usage"):
                count = d["usage"]["completion_tokens"]
    end = time.perf_counter()
    if first is None or not count:
        raise RuntimeError("返事かトークン数が届きませんでした")
    return first - start, (end - first) / max(1, count - 1), count


def pct(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(len(values) * q))]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://127.0.0.1:18000")
    p.add_argument("--concurrency", type=int, nargs="+", default=[1, 2, 4, 8])
    p.add_argument("--requests", type=int, default=32, help="各条件で送る件数")
    p.add_argument("--tokens", type=int, default=128, help="1件あたり生成するトークン数")
    a = p.parse_args()
    call(a.url, 0, 16)  # 準備運転
    print("| 同時数 | 合計 tok/s | TTFT p50 / p99 (ms) | TPOT p50 / p99 (ms) |\n|---|---|---|---|")
    for c in a.concurrency:
        start = time.perf_counter()
        with ThreadPoolExecutor(c) as pool:
            rows = list(pool.map(lambda i: call(a.url, i, a.tokens), range(a.requests)))
        wall = time.perf_counter() - start
        ttft, tpot = [r[0] * 1000 for r in rows], [r[1] * 1000 for r in rows]
        print(f"| {c} | {sum(r[2] for r in rows) / wall:.1f} | {pct(ttft, .5):.0f} / {pct(ttft, .99):.0f} "
              f"| {pct(tpot, .5):.1f} / {pct(tpot, .99):.1f} |", flush=True)
