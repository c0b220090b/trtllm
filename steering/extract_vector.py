"""対になる2つの性格で返事をさせ、内部の値の差からステアリングのベクトルを作る。

  python extract_vector.py --model google/gemma-4-12B-it --out vector.pt

別の感情にしたいときは POSITIVE と NEGATIVE を書き換える（1本目同士、2本目同士が対になる）。
"""
import argparse

import torch

from common import QUESTIONS, encode, find_layers, generate, load

POSITIVE = [
    "あなたはとても陽気で、いつも元気いっぱいに楽しそうに話します。2〜3文で答えてください。",
    "あなたは明るく前向きで、何にでもわくわくしています。2〜3文で答えてください。",
]
NEGATIVE = [
    "あなたはとても陰気で、いつも元気がなく憂うつそうに話します。2〜3文で答えてください。",
    "あなたは暗く後ろ向きで、何にも興味が持てません。2〜3文で答えてください。",
]


def response_activations(model, layers, ids, start):
    """返答部分のトークンについて、全層の平均活性と平均ノルムを返す。"""
    means, norms, handles = {}, {}, []
    for i, layer in enumerate(layers):
        def hook(_m, _i, out, i=i):
            h = (out[0] if isinstance(out, tuple) else out)[0, start:].float()
            means[i], norms[i] = h.mean(0).cpu(), h.norm(dim=-1).mean().cpu()
        handles.append(layer.register_forward_hook(hook))
    try:
        with torch.no_grad():
            model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
    finally:
        for h in handles:
            h.remove()
    n = range(len(layers))
    return torch.stack([means[i] for i in n]), torch.stack([norms[i] for i in n])


def extract(args, tok, model, layers):
    diffs, norms = [], []
    jobs = [(p, n, q) for p, n in zip(POSITIVE, NEGATIVE) for q in QUESTIONS]
    for k, (pos, neg, q) in enumerate(jobs, 1):
        acts = []
        for system in (pos, neg):
            enc = encode(tok, model, system, [{"role": "user", "content": q}])
            ids, text = generate(tok, model, enc, 48)
            a, n = response_activations(model, layers, ids, enc["input_ids"].shape[1])
            acts.append(a)
            norms.append(n)
            if k == 1:
                print("  例:", text)
        diffs.append(acts[0] - acts[1])
        print(f"\r{k}/{len(jobs)}", end="", flush=True)
    diffs = torch.stack(diffs)                       # [組, 層, 次元]
    direction = torch.nn.functional.normalize(diffs.mean(0), dim=-1)
    # 各組の差が平均方向とどれだけ揃うか。1に近いほど一貫した方向。
    agree = torch.nn.functional.cosine_similarity(diffs, direction[None], dim=-1).mean(0)
    torch.save({"direction": direction, "norm": torch.stack(norms).mean(0),
                "model": args.model}, args.vector)
    print(f"\n保存: {args.vector}\n層ごとの一貫性:")
    for i, a in enumerate(agree.tolist()):
        print(f"  層{i:>3}: {a:.3f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="google/gemma-4-12B-it")
    p.add_argument("--out", dest="vector", default="vector.pt")
    p.add_argument("--4bit", dest="four_bit", action="store_true", help="bitsandbytesの4bitで読む")
    a = p.parse_args()
    tok, model = load(a)
    extract(a, tok, model, find_layers(model))
