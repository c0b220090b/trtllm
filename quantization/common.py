"""校正と確認に使う文と、返事を作る部品。"""
import torch

SYSTEM = "あなたは親切なアシスタントです。友達に話すように、2〜3文で短く答えてください。"

# 校正に使う話題
QUESTIONS = [
    "今日は何をしていたの？", "雨の日はどう過ごす？", "好きな食べ物は？", "朝は得意？",
    "最近買ったものはある？", "休みの日の予定は？", "海と山ならどっち？", "部屋の掃除はする？",
    "夜ふかしについてどう思う？", "おすすめの飲み物は？", "散歩は好き？", "冬はどんな季節？",
    "ゲームで負けたらどうする？", "新しいことを始めるとしたら？", "電車の中では何をする？",
    "動物は好き？", "料理をするなら何を作る？", "子どものころの思い出は？",
    "月曜日についてどう思う？", "旅行に行くならどこ？",
]

# 量子化の前後を比べるための文（校正には使わない）
CHECK = ["明日テストなんだけど、どうしよう？", "ただいま。今日は疲れたよ。", "一緒に出かけようよ", "最近どう？", "眠れないんだ"]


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
