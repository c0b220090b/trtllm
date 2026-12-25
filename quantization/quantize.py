"""Gemma 4 を ModelOpt で4bitに量子化し、TensorRT-LLM で読める形で保存する。

  python quantize.py --model google/gemma-4-12B-it --out ~/models/gemma4-12b-w4a16

1. 元のモデルに日本語の返事を作らせる（校正用と確認用に分ける）
2. 校正用の会話で量子化する。画像と音声の部分は元の精度のまま残す
3. 確認用の会話で、次のトークンの予測が量子化の前後でどれだけ一致するかを測る
4. 保存し、使う長さに合わせて位置の表(RoPE)を小さくする
"""
import argparse
import json
import pathlib
import shutil

import modelopt.torch.quantization as mtq
import torch
import transformers
from modelopt.torch.export import export_hf_checkpoint
from transformers import AutoConfig, AutoTokenizer

from common import CHECK, QUESTIONS, SYSTEM, encode, generate

FORMATS = {
    "w4a16_nvfp4": mtq.W4A16_NVFP4_CFG,          # 重みだけ4bit。計算の途中は元の精度
    "nvfp4": mtq.NVFP4_DEFAULT_CFG,              # 重みも計算の途中も4bit
    "nvfp4_mlp_only": mtq.NVFP4_MLP_ONLY_CFG,    # attentionを元の精度で残す
    "int4_awq": {**mtq.INT4_AWQ_CFG, "algorithm": {"method": "awq_lite", "alpha_step": 1}},
}


def make_dialogues(tok, model, texts, new_tokens):
    """(会話全体のトークン, 返事の開始位置, 返事) を作る。"""
    rows = []
    for i, text in enumerate(texts, 1):
        enc = encode(tok, model, SYSTEM, [{"role": "user", "content": text}])
        ids, reply = generate(tok, model, enc, new_tokens)
        rows.append((ids, enc["input_ids"].shape[1], reply))
        print(f"\r会話を作成中 {i}/{len(texts)}", end="", flush=True)
    print()
    return rows


@torch.no_grad()
def logits_of(model, row):
    ids, start, _ = row
    out = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
    return out.logits[0, start - 1:-1].float().cpu()


def copy_processor_config(model, out):
    """TensorRT-LLM の読み込みに必要だが、ModelOpt は保存しない。"""
    name = "processor_config.json"
    if pathlib.Path(model).is_dir():
        src = pathlib.Path(model) / name
        if not src.exists():
            print(f"注意: {src} がありません。TensorRT-LLM で読めない可能性があります。")
            return
    else:
        from huggingface_hub import hf_hub_download
        src = hf_hub_download(model, name)
    shutil.copyfile(src, out / name)


def shrink_positions(out, length):
    """最大長ぶんの RoPE の表が層ごとにVRAMに載るので、使う長さまで減らす。"""
    path = out / "config.json"
    shutil.copyfile(path, out / "config.json.orig")
    config = json.loads(path.read_text())
    text = config.get("text_config", config)
    before = text["max_position_embeddings"]
    text["max_position_embeddings"] = min(before, length)
    path.write_text(json.dumps(config, ensure_ascii=False, indent=2))
    print(f"max_position_embeddings: {before} -> {text['max_position_embeddings']}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default="google/gemma-4-12B-it")
    p.add_argument("--out", required=True)
    p.add_argument("--format", choices=FORMATS, default="w4a16_nvfp4")
    p.add_argument("--new-tokens", type=int, default=96)
    p.add_argument("--max-positions", type=int, default=8192, help="入力と返事を合わせた最大の長さ")
    a = p.parse_args()
    out = pathlib.Path(a.out).expanduser()
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} は空ではありません。別の保存先を指定してください。")

    tok = AutoTokenizer.from_pretrained(a.model)
    # 画像・音声の部分も含めた元のクラスで読む（推論サーバーが読める形で保存するため）
    cls = getattr(transformers, AutoConfig.from_pretrained(a.model).architectures[0])
    kw = {"device_map": {"": 0}} if torch.cuda.is_available() else {}
    model = cls.from_pretrained(a.model, dtype=torch.bfloat16, **kw).eval()

    calib = make_dialogues(tok, model, QUESTIONS, a.new_tokens)
    check = make_dialogues(tok, model, CHECK, a.new_tokens)
    before = [logits_of(model, r) for r in check]

    def calibrate(m):
        for i, (ids, _, _) in enumerate(calib, 1):
            m(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
            print(f"\r校正中 {i}/{len(calib)}", end="", flush=True)
        print()

    with torch.no_grad():
        mtq.quantize(model, FORMATS[a.format], calibrate)
    mtq.disable_quantizer(model, lambda name: "language_model" not in name)
    used = sum(1 for n, m in model.named_modules()
               if n.endswith("weight_quantizer") and getattr(m, "is_enabled", False))
    if not used:
        raise SystemExit("量子化された層がありません。モデルの構造を確認してください。")

    same = total = 0
    kl = 0.0
    for row, ref in zip(check, before):
        new = logits_of(model, row)
        same += (new.argmax(-1) == ref.argmax(-1)).sum().item()
        kl += torch.nn.functional.kl_div(new.log_softmax(-1), ref.log_softmax(-1),
                                         log_target=True, reduction="sum").item()
        total += len(ref)

    out.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        export_hf_checkpoint(model, export_dir=str(out))
    tok.save_pretrained(out)
    copy_processor_config(a.model, out)
    shrink_positions(out, a.max_positions)
    report = {"model": a.model, "format": a.format, "quantized_layers": used,
              "top1_match": round(same / total, 4), "kl_per_token": round(kl / total, 5),
              "size_gb": round(sum(f.stat().st_size for f in out.glob("*.safetensors")) / 1e9, 2)}
    (out / "quantize_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("保存:", out)


if __name__ == "__main__":
    main()
