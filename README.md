# trtllm

[TensorRT-LLM](https://github.com/NVIDIA/TensorRT-LLM) で試したことの記録です。量子化、ステアリングなど、実験ごとにフォルダを分けて少しずつ足していきます。

## 試したこと

| 実験 | 内容 | 結果 |
|---|---|---|
| [quantization](quantization) | Gemma 4 12B を ModelOpt で4bitに量子化し、4bitの形式を比べる | 重み 8.25GB。W4A16 が元のモデルに一番近かった |
| [vram](vram) | VRAM が何に使われているかを調べて減らす | 30.7GB → **14.2GB** |
| [steering](steering) | 再学習なしで、動かしたまま話し方を変える | 強さ -0.05〜+0.08 で自然に変化 |

速さは、Gemma 4 12B（W4A16）を同時1件で動かして **55.1 トークン/秒** でした（ステアリングなし）。

## 環境

- GPU: RTX PRO 4500 Blackwell（32GB）
- TensorRT-LLM 1.3.0（PyTorch バックエンド、公式コンテナ）

## 動かす

先に [quantization](quantization) の手順でモデルを作ります。

```bash
cd serve
MODEL=~/models/gemma4-12b-w4a16 ./serve.sh
python bench.py --concurrency 1       # 別のターミナルで
```

`http://127.0.0.1:18000/v1` で OpenAI 形式の API が使えます。モデル名は `/model` です。認証はないので、共有マシンではほかのユーザーからも使える点に注意してください。

`PORT` `GPU` `MAX_BATCH` `MAX_SEQ` などを環境変数で変えられます。2件以上の同時処理は、まだ実機で測っていません。

## そのほか

- [troubleshooting.md](troubleshooting.md): エラーと直し方
- [triton](https://github.com/c0b220090b/triton): Triton Inference Server の実験
