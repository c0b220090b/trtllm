#!/usr/bin/env bash
# 量子化した Gemma 4 を TensorRT-LLM (PyTorchバックエンド) で起動する
#   MODEL=~/models/gemma4-12b-w4a16 ./serve.sh
#   MODEL=~/models/gemma4-12b-w4a16 VECTOR=../steering/vector.pt ./serve.sh      ステアリングつき
# ほかに変えられるもの: PORT GPU LAYER MAX_BATCH MAX_SEQ KV_TOKENS NAME
set -euo pipefail
: "${MODEL:?量子化したモデルのフォルダを MODEL に指定してください}"
here="$(cd "$(dirname "$0")" && pwd)"
model="$(realpath "$MODEL")"
max_batch="${MAX_BATCH:-1}"
max_seq="${MAX_SEQ:-4096}"
kv_tokens="${KV_TOKENS:-$((max_seq * (max_batch > 2 ? max_batch : 2)))}"
name="${NAME:-trtllm-gemma4}"
for f in config.json processor_config.json; do
  [ -f "$model/$f" ] || { echo "$model/$f がありません"; exit 1; }
done
if docker inspect "$name" >/dev/null 2>&1; then
  echo "コンテナ $name がもうあります。docker stop $name で止めるか、NAME を変えてください。"; exit 1
fi

work="$here/run"
mkdir -p "$work"
cat > "$work/trt.yaml" <<Y
attn_backend: FLASHINFER        # Gemma 4 の head size 512 は標準のMMHAで動かない (1.3.0)
kv_cache_config:
  max_tokens: $kv_tokens
  enable_block_reuse: false     # ステアリングの強さが違う計算を使い回さない
Y
opts=()
start="exec trtllm-serve /model --host 0.0.0.0 --port 8000 --max_batch_size $max_batch \
  --max_num_tokens $max_seq --max_seq_len $max_seq --config /run_trt/trt.yaml"
if [ -n "${VECTOR:-}" ]; then
  cp "$VECTOR" "$work/vector.pt"
  rm -f "$work/strength.json" "$work/applied.json"
  opts+=(-v "$here/../steering/steer_patch.py:/steer_patch.py:ro" -e STEER_DIR=/run_trt -e STEER_VECTOR=vector.pt -e "STEER_LAYER=${LAYER:-24}")
  start="python3 /steer_patch.py && $start"
fi
# 127.0.0.1 だけに公開する。認証はないので、同じマシンのほかのユーザーからは使える
exec docker run --rm --name "$name" --gpus "\"device=${GPU:-0}\"" --ipc=host \
  -p "127.0.0.1:${PORT:-18000}:8000" -v trtllm-cache:/root/.cache \
  -v "$model:/model:ro" -v "$work:/run_trt" ${opts[@]+"${opts[@]}"} \
  nvcr.io/nvidia/tensorrt-llm/release:1.3.0 bash -c "$start"
