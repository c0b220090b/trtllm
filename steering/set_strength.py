"""起動中のサーバーのステアリングの強さを変える（サーバー全体で1つの値）。

  python set_strength.py 0.06                 強さだけ変える
  python set_strength.py --sweep -0.08 -0.04 0 0.04 0.08     同じ質問への返事を並べる
"""
import argparse
import json
import os
import pathlib
import time
import urllib.request

RUN = pathlib.Path(__file__).resolve().parent.parent / "serve/run"


def set_strength(strength, timeout=5):
    """強さを変え、GPU側に反映されるまで待つ。"""
    seq = time.time_ns()
    tmp = RUN / "strength.json.tmp"
    tmp.write_text(json.dumps({"seq": seq, "strength": strength}))
    os.replace(tmp, RUN / "strength.json")
    end = time.time() + timeout
    while time.time() < end:
        try:
            if json.loads((RUN / "applied.json").read_text())["seq"] == seq:
                return
        except (OSError, ValueError):
            pass
        time.sleep(0.005)
    raise SystemExit("反応がありません。サーバーのログに Steering ready があるか確認してください。")


def ask(url, text):
    body = {"model": "/model", "temperature": 0, "max_tokens": 120,
            "messages": [{"role": "user", "content": text + "（2〜3文で）"}],
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as res:
        return json.loads(res.read())["choices"][0]["message"]["content"].strip().replace("\n", " ")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("strength", type=float, nargs="?")
    p.add_argument("--sweep", type=float, nargs="+")
    p.add_argument("--url", default="http://127.0.0.1:18000")
    a = p.parse_args()
    if a.sweep:
        for q in ("明日テストなんだけど、どうしよう？", "ただいま。今日は疲れたよ。"):
            print(f"\n## {q}")
            for s in a.sweep:
                set_strength(s)
                print(f"- {s:+.2f}: {ask(a.url, q)}")
        set_strength(0.0)
    elif a.strength is not None:
        set_strength(a.strength)
        print(f"強さ {a.strength:+.3f}")
    else:
        p.error("強さか --sweep を指定してください")
