import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flagged_review.build import ANNOTATIONS, LLM_SEED, load_goemotions
from flagged_review.core import LLM_TEXTS

MODELS = {"qwen3:8b": "qwen3_8b", "llama3.1:8b": "llama31_8b"}
SERVER = "http://localhost:11434/api/generate"


def system_prompt(emotions):
    return ("You annotate Reddit comments for emotions. For each emotion in the list, write the emotion name, a colon, and 1 if the "
            "comment expresses it or 0 if not. One line per emotion, in the given order, nothing else.\nEmotions: " + ", ".join(emotions))


def post(body):
    request = urllib.request.Request(SERVER, json.dumps(body).encode(), {"Content-Type": "application/json"})
    for attempt in range(5):
        try:
            return json.load(urllib.request.urlopen(request, timeout=300))
        except Exception:
            if attempt == 4:
                raise
            time.sleep(10 * (attempt + 1))


def annotate(model, text, emotions, system):
    if model.startswith("llama"):
        base = (f"<|start_header_id|>system<|end_header_id|>\n\n{system}<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n"
                f"Comment: {text}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n")
    else:
        base = (f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\nComment: {text} /no_think<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n\n</think>\n\n")
    answer, labels, logits, greedy = "", [], [], []
    for e in emotions:
        r = post({"model": model, "raw": True, "stream": False, "prompt": base + answer + f"{e}: ", "logprobs": True, "top_logprobs": 10,
                  "options": {"temperature": 0, "num_predict": 1, "seed": 0}})
        token = r["logprobs"][0]
        top = {x["token"]: x["logprob"] for x in token["top_logprobs"]}
        floor = min(top.values()) - 1.0
        l1, l0 = top.get("1", floor), top.get("0", floor)
        y = int(l1 > l0)
        labels.append(y)
        logits.append(l1 - l0)
        greedy.append(token["token"])
        answer += f"{e}: {y}\n"
    return labels, logits, greedy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="qwen3:8b", choices=sorted(MODELS))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    _, emotions, texts = load_goemotions()
    texts = texts.iloc[np.sort(np.random.default_rng(LLM_SEED).choice(len(texts), LLM_TEXTS, replace=False))]
    if args.limit:
        texts = texts.iloc[:args.limit]
    out = Path(args.output) if args.output else ANNOTATIONS / f"goemotions_{MODELS[args.model]}.jsonl"
    done = {json.loads(line)["id"] for line in open(out)} if out.exists() else set()
    system = system_prompt(emotions)
    with open(out, "a") as f:
        for text_id, text in texts.items():
            if str(text_id) in done:
                continue
            labels, logits, greedy = annotate(args.model, text, emotions, system)
            f.write(json.dumps(dict(id=str(text_id), labels=labels, logit=logits, greedy_token=greedy)) + "\n")
            f.flush()


if __name__ == "__main__":
    main()
