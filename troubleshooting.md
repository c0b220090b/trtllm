# つまずいたところ

Gemma 4 12B を TensorRT-LLM 1.3.0 で動かしたときの記録です。

## TensorRT-LLM

### `Head size 512 is not supported by MMHA`
標準の attention カーネルが Gemma 4 の head size に対応していません。設定ファイルで FlashInfer に切り替えます（`serve.sh` で設定済み）。

```yaml
attn_backend: FLASHINFER
```

### `processor_config.json` がなくて起動しない
ModelOpt で保存したフォルダには含まれません。元のモデルからコピーします（`quantize.py` が自動で行います）。

```bash
hf download google/gemma-4-12B-it processor_config.json --local-dir <モデルのフォルダ>
```

## ModelOpt

### `torch.jit.script` のエラー
torch 2.16 では動きませんでした。`torch<2.16` を入れます。

### `Python.h` が見つからない
量子化用のカーネルをその場でコンパイルするときに必要です。`uv` で入れた Python なら、次のように場所を教えます。

```bash
export C_INCLUDE_PATH="$(python -c 'import sysconfig; print(sysconfig.get_path("include"))')"
```

### FP4 カーネルの block pointer のエラー
OpenAI Triton（GPU向けの言語。推論サーバーの Triton とは別物）3.9 で block pointer がなくなったためです。ModelOpt 0.49.0 の `fp4_kernel_hopper.py` では直っています。
