"""TensorRT-LLM 1.3.0 の Gemma 4 に、活性ステアリングを足す（コンテナの中で起動前に1回だけ実行される）。

仕組み: 指定した層の出力に、GPU上の固定の場所(buffer)の値を毎回足す。機嫌を変えるときは、その場所の
中身だけを書き換える。場所が変わらないので、計算手順を記録して再生する CUDA Graph のままでも効く。
"""
import importlib.util
import pathlib

HELPER = '''

# ---- 活性ステアリング (steer_patch.py が追加) ----
class _Steering:
    """STEER_DIR/strength.json を見張り、変わったら buffer を書き換えて applied.json で知らせる。"""

    def __init__(self, hidden_size, dtype, device):
        import json
        import os
        import threading
        import time

        self.layer = int(os.environ["STEER_LAYER"])
        folder = os.environ["STEER_DIR"]
        v = torch.load(os.path.join(folder, os.environ["STEER_VECTOR"]), map_location="cpu", weights_only=True)
        unit = (v["direction"][self.layer] * v["norm"][self.layer]).float()
        if unit.numel() != hidden_size:
            raise ValueError(f"steering vector size {unit.numel()} != hidden size {hidden_size}")
        self.buffer = torch.zeros(hidden_size, dtype=dtype, device=device)
        unit = unit.to(device)

        def read(name):
            try:
                with open(os.path.join(folder, name)) as f:
                    return json.load(f)
            except (OSError, ValueError):
                return None

        def apply(seq, strength):
            with torch.inference_mode():
                self.buffer.copy_((unit * strength).to(dtype))
                if self.buffer.is_cuda:
                    torch.cuda.current_stream(device).synchronize()
            tmp = os.path.join(folder, "applied.json.tmp")
            with open(tmp, "w") as f:
                json.dump({"seq": seq, "strength": strength}, f)
            os.replace(tmp, os.path.join(folder, "applied.json"))

        def watch():
            last = (read("strength.json") or {}).get("seq")   # 起動前の指示は使わない
            while True:
                d = read("strength.json")
                if d and d.get("seq") != last:
                    last = d["seq"]
                    apply(last, max(-0.3, min(0.3, float(d["strength"]))))
                time.sleep(0.004)

        threading.Thread(target=watch, daemon=True).start()
        logger.info(f"Steering ready: layer={self.layer}, hidden={hidden_size}")
# ---- ここまで ----

'''

CLASS = "class Gemma4TextModel(DecoderModel):\n"
RULE = "# ---------------------------------------------------------------------------\n# Gemma4 Text Model\n"
LOOP_OLD = '''            else:
                hidden_states, pre_normed = layer_out, None
'''
LOOP_NEW = LOOP_OLD + '''            if i == steering.layer:
                hidden_states = hidden_states + steering.buffer.to(hidden_states.dtype)
                pre_normed = None  # 足した後の値で、次の層の正規化を計算し直す
'''
START_OLD = "        pre_normed = None\n        for i, decoder_layer in enumerate(self.layers):\n"
START_NEW = '''        steering = getattr(self, "_steering", None)
        if steering is None:
            steering = self._steering = _Steering(
                hidden_states.shape[-1], hidden_states.dtype, hidden_states.device)
''' + START_OLD


def patched(source):
    if "class _Steering" in source:
        return source
    for text in (RULE, CLASS, LOOP_OLD, START_OLD):
        if source.count(text) != 1:
            raise SystemExit("想定と違う版です。TensorRT-LLM 1.3.0 で使ってください。")
    return source.replace(RULE, HELPER + RULE).replace(START_OLD, START_NEW).replace(LOOP_OLD, LOOP_NEW)


if __name__ == "__main__":
    root = pathlib.Path(importlib.util.find_spec("tensorrt_llm").submodule_search_locations[0])
    path = root / "_torch/models/modeling_gemma4.py"
    path.write_text(patched(path.read_text()))
    compile(path.read_text(), str(path), "exec")
    print("ステアリングを追加しました:", path, flush=True)
