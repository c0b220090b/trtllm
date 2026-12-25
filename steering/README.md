# 活性ステアリング: 動かしたまま話し方を変える

指定した層の出力に「陽気⇔陰気」の方向のベクトルを足し、再学習なしで口調を変えます。

## 使い方

モデルと Python の環境は、[quantization](../quantization) で作ったものを使います。

```bash
python extract_vector.py --model google/gemma-4-12B-it --out vector.pt
MODEL=~/models/gemma4-12b-w4a16 VECTOR=vector.pt LAYER=24 ../serve/serve.sh
```

別のターミナルで強さを変えます。サーバーの再起動は不要です。

```bash
python set_strength.py --sweep -0.08 -0.04 0 0.04 0.08
python set_strength.py 0.06
```

## 仕組み

TensorRT-LLM は CUDA Graph で計算手順を記録して再生するので、途中で値を渡しても反映されません。そこで、GPU上の固定の場所に置いたベクトルを毎回足し、強さを変えるときはその中身だけを書き換えます。[`steer_patch.py`](steer_patch.py) がコンテナの起動時に、TensorRT-LLM 1.3.0 の Gemma 4 の実装へこの処理を加えます。

## 結果

12B の層24では、±0.2 は強すぎ、-0.05〜+0.08 くらいが自然でした。

## 制限

強さはサーバー全体で1つです。リクエストごとに変えたい場合は、[triton の dynamic-batching](https://github.com/c0b220090b/triton/tree/main/dynamic-batching) を見てください。
