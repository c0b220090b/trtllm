# 量子化: Gemma 4 12B を4bitにする

[ModelOpt](https://github.com/NVIDIA/Model-Optimizer) で量子化し、TensorRT-LLM で読める形で保存します。

## 使い方

```bash
python -m venv .venv && source .venv/bin/activate
pip install "torch<2.16" transformers accelerate nvidia-modelopt
hf auth login
python quantize.py --model google/gemma-4-12B-it --out ~/models/gemma4-12b-w4a16
```

形式は `--format` で変えられます（`w4a16_nvfp4` `nvfp4` `nvfp4_mlp_only` `int4_awq`）。

## 結果

| 形式 | 次トークンの一致率 | 1トークンあたりの KL | 重みの大きさ |
|---|---|---|---|
| **W4A16_NVFP4** | **77.9%** | **0.404** | 8.25 GB |
| INT4 AWQ (`alpha_step=1`) | 76.6% | 0.629 | 7.91 GB |
| NVFP4 | 72.4% | 0.747 | 8.25 GB |

日本語の短い会話35件で校正し、別の数件で測った小さな比較です。一般的な精度の指標（MMLUなど）ではありません。

> 数字は、公開用に整理する前のスクリプトで測ったものです。校正用の文などが違うので、このリポジトリのスクリプトでは値が少し変わります。

重みだけを4bitにする W4A16 が、計算の途中まで4bitにする NVFP4 より元のモデルに近い結果でした。大きさはほぼ同じなので、以降の実験では W4A16 を使っています。
