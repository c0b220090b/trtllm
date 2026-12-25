"""ベクトル作成に使う話題と、モデルを動かす部品。"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# ベクトル作成に使う話題
QUESTIONS = [
    "今日は何をしていたの？", "雨の日はどう過ごす？", "好きな食べ物は？", "朝は得意？",
    "最近買ったものはある？", "休みの日の予定は？", "海と山ならどっち？", "部屋の掃除はする？",
    "夜ふかしについてどう思う？", "おすすめの飲み物は？", "散歩は好き？", "冬はどんな季節？",
    "ゲームで負けたらどうする？", "新しいことを始めるとしたら？", "電車の中では何をする？",
    "動物は好き？", "料理をするなら何を作る？", "子どものころの思い出は？",
    "月曜日についてどう思う？", "旅行に行くならどこ？",
]


def load(args):
    tok = AutoTokenizer.from_pretrained(args.model)
    kw = {}
    if args.four_bit:
        from transformers import BitsAndBytesConfig
        kw["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16)
    if torch.cuda.is_available():
        kw["device_map"] = {"": 0}
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype="auto", **kw).eval()
    return tok, model


def find_layers(model):
    """言語モデル側のデコーダ層を探す（画像・音声側は除外）。"""
    found = [(n, m) for n, m in model.named_modules()
             if isinstance(m, torch.nn.ModuleList) and n.split(".")[-1] in ("layers", "h")
             and not any(w in n for w in ("vision", "visual", "audio"))]
    if not found:
        raise SystemExit("デコーダ層が見つかりません。find_layers を調整してください。")
    return max(found, key=lambda x: len(x[1]))[1]


def encode(tok, model, system, messages):
    kw = dict(add_generation_prompt=True, return_tensors="pt", return_dict=True,
              enable_thinking=False)
    try:
        enc = tok.apply_chat_template([{"role": "system", "content": system}] + messages, **kw)
    except Exception:  # systemロール非対応のテンプレート
        first = {"role": "user", "content": system + "\n\n" + messages[0]["content"]}
        enc = tok.apply_chat_template([first] + messages[1:], **kw)
    return {k: enc[k].to(model.device) for k in ("input_ids", "attention_mask")}


def generate(tok, model, enc, max_new_tokens, sample=False, seed=0, penalty=1.0):
    torch.manual_seed(seed)
    opts = dict(do_sample=True, temperature=0.8, top_p=0.95) if sample else dict(do_sample=False)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new_tokens,
                             repetition_penalty=penalty,
                             pad_token_id=tok.pad_token_id or tok.eos_token_id, **opts)
    return out, tok.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
