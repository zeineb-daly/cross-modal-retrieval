"""Draw random text-to-image failures of CLIP (the correct image is not ranked first).

Run src.eval_clip first: it saves the vectors in checkpoints/.
The draw is random with a fixed seed, so the cases are not picked for their effect.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from src.data import load_split
from src.metrics import ranks_from_similarity


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data")
    parser.add_argument("--model", default="clip-vit-base-patch32")
    parser.add_argument("--n", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    names, captions = load_split(args.data, "test")
    flat = [c for five in captions for c in five]
    z = np.load(f"checkpoints/{args.model}_test.npz")
    sim = z["images"] @ z["texts"].T
    _, rank = ranks_from_similarity(sim)
    failures = np.flatnonzero(rank > 1)
    print(f"{len(failures)} failures out of {len(rank)} captions, "
          f"{100 * (rank[failures] <= 5).mean():.0f}% have the correct image in the top 5")
    order = np.random.RandomState(args.seed).permutation(failures)
    cases, used = [], set()
    for q in order:
        if q // 5 in used:  # at most one caption per image
            continue
        used.add(q // 5)
        top = np.argsort(-sim[:, q])[:3]
        cases.append({"caption_id": int(q), "caption": flat[q], "rank": int(rank[q]),
                      "expected": names[q // 5], "expected_score": round(float(sim[q // 5, q]), 3),
                      "top3": [names[t] for t in top], "top3_scores": [round(float(sim[t, q]), 3) for t in top]})
        if len(cases) == args.n:
            break
    Path("results").mkdir(exist_ok=True)
    Path("results/failure_sample.json").write_text(json.dumps(cases, indent=1))
    print(json.dumps(cases))


if __name__ == "__main__":
    main()
