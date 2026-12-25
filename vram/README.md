# VRAM を減らす: 30.7GB → 14.2GB

Gemma 4 12B（W4A16、重み 8.25GB）を TensorRT-LLM で動かしたときの、VRAM の使い道を調べました。

| 設定 | VRAM |
|---|---|
| W4A16 で量子化、KVキャッシュは初期設定 | 30.7 GB |
| ＋KVキャッシュを8192トークンに制限 | 18.3 GB |
| **＋`max_position_embeddings` を 262144 → 8192** | **14.2 GB** |

## 1. KVキャッシュ

初期設定では、空いているVRAMの大部分を先に確保します。使う分だけに制限します。

```yaml
kv_cache_config:
  max_tokens: 8192
```

## 2. RoPE の表

KVキャッシュを減らしても、重みとの差がまだ約10GBありました。そのうち約4GBは、`max_position_embeddings`（262144）の長さぶんの RoPE の表で、global attention の8層それぞれがVRAMに持っていました。`--max_seq_len` を小さくしても減りません。

`config.json` の `max_position_embeddings` を、実際に使う長さに書き換えると消えます。

どちらもこのリポジトリのスクリプトに入っています（`serve/serve.sh` と `quantization/quantize.py --max-positions`）。
