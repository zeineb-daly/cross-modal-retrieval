"""Check why some queries fail: rewrite the caption, or use a larger model, and look at the rank of the correct image.

Run src.eval_clip first: it saves the image vectors in checkpoints/.
"""
import argparse
import json

import numpy as np
import torch

from src.data import load_split
from src.eval_clip import encode_texts, fill


def main():
    from transformers import CLIPModel, CLIPProcessor

    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    args = parser.parse_args()
    names, _ = load_split(args.data, "test")
    sample = json.load(open("results/failure_sample.json"))
    tests = json.load(open("configs/failure_tests.json"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = {t["case"]: {} for t in tests}
    for short in ("clip-vit-base-patch32", "clip-vit-large-patch14"):
        images = np.load(f"checkpoints/{short}_test.npz")["images"]
        model = CLIPModel.from_pretrained("openai/" + short).eval().to(device)
        proc = CLIPProcessor.from_pretrained("openai/" + short)
        for t in tests:
            c = sample[t["case"] - 1]
            texts = [fill("{}", x) for x in [c["caption"]] + t["rewrites"]]
            sim = images @ encode_texts(model, proc, texts, device).T
            good, first = names.index(c["expected"]), names.index(c["top3"][0])
            for k, text in enumerate(texts):
                out[t["case"]].setdefault(text, {})[short] = {
                    "rank": int((sim[:, k] >= sim[good, k]).sum()),
                    "expected": round(float(sim[good, k]), 3), "wrong_image": round(float(sim[first, k]), 3)}
        del model
    json.dump(out, open("results/failure_tests.json", "w"), indent=1)
    for case, rows in out.items():
        for text, r in rows.items():
            print(case, "|", " ".join(f"{m['rank']} {m['expected']} {m['wrong_image']}" for m in r.values()), "|", text)


if __name__ == "__main__":
    main()
