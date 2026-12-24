"""Zero-shot CLIP + FAISS on the Flickr8k test set, with two ablations.

The main setting (ViT-B/32, caption only) was fixed before looking at the results.
Ablation 1 changes only the text template, ablation 2 changes only the backbone.
"""
import argparse
import json
import time
from pathlib import Path

import faiss
import numpy as np
import torch
from PIL import Image

from src.data import load_split
from src.metrics import evaluate, ranks_from_similarity


def fill(template, caption):
    caption = caption.rstrip(" .")
    if template != "{}":
        caption = caption[:1].lower() + caption[1:]
    return template.format(caption)


def unit(x):
    x = x if torch.is_tensor(x) else x.pooler_output  # depends on the transformers version
    return torch.nn.functional.normalize(x.float(), dim=-1).cpu().numpy()


@torch.no_grad()
def encode_images(model, proc, paths, device, batch=50):
    out = []
    for i in range(0, len(paths), batch):
        images = [Image.open(p).convert("RGB") for p in paths[i:i + batch]]
        out.append(unit(model.get_image_features(**proc(images=images, return_tensors="pt").to(device))))
    return np.concatenate(out)


@torch.no_grad()
def encode_texts(model, proc, texts, device, batch=250):
    out = []
    for i in range(0, len(texts), batch):
        x = proc(text=texts[i:i + batch], return_tensors="pt", padding=True, truncation=True).to(device)
        out.append(unit(model.get_text_features(**x)))
    return np.concatenate(out)


def faiss_search(database, queries, k=10):
    """Exact search. The vectors have norm 1, so the inner product is the cosine similarity."""
    index = faiss.IndexFlatIP(database.shape[1])
    index.add(database.astype("float32"))
    start = time.time()
    _, ids = index.search(queries.astype("float32"), k)
    return ids, 1000 * (time.time() - start) / len(queries)


def bootstrap(ranks_t2i, seed, n=1000):
    """95% interval of text-to-image R@1. Images are resampled, with their 5 captions."""
    hits = (np.asarray(ranks_t2i).reshape(-1, 5) == 1).mean(axis=1)
    rng = np.random.RandomState(seed)
    means = [hits[rng.randint(0, len(hits), len(hits))].mean() for _ in range(n)]
    return [round(100 * float(v), 1) for v in np.percentile(means, [2.5, 97.5])]


def score(img, txt, seed):
    sim = img @ txt.T
    result = evaluate(sim)
    ids, ms = faiss_search(img, txt)
    owner = np.arange(len(txt)) // 5
    recall = 100 * float((ids == owner[:, None]).any(axis=1).mean())
    assert abs(recall - result["text_to_image"]["R@10"]) < 0.1, "FAISS and the metrics disagree"
    _, t2i = ranks_from_similarity(sim)
    result = {d: {k: round(v, 3) for k, v in m.items()} for d, m in result.items()}
    result["t2i_R@1_95ci"] = bootstrap(t2i, seed)
    result["faiss_ms_per_query"] = round(ms, 4)
    return result


def main():
    from transformers import CLIPModel, CLIPProcessor

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/clip.json")
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", default="results")
    parser.add_argument("--demo", action="store_true", help="100 images and the main model only")
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    device = "cuda" if torch.cuda.is_available() else "cpu"
    names, captions = load_split(args.data, "test")
    if args.demo:
        names, captions = names[:100], captions[:100]
    paths = [Path(args.data) / "Flicker8k_Dataset" / n for n in names]
    flat = [c for five in captions for c in five]
    main_model, main_template = cfg["main"]["model"], cfg["main"]["template"]
    report = {"test_images": len(names), "main": cfg["main"], "prompt_ablation": {}, "backbone_ablation": {}}
    Path("checkpoints").mkdir(exist_ok=True)

    for name in [main_model] if args.demo else cfg["backbones"]:
        model = CLIPModel.from_pretrained(name).eval().to(device)
        proc = CLIPProcessor.from_pretrained(name)
        start = time.time()
        img = encode_images(model, proc, paths, device)
        image_ms = 1000 * (time.time() - start) / len(paths)
        for label, template in cfg["templates"].items():
            if name != main_model and label != main_template:
                continue
            txt = encode_texts(model, proc, [fill(template, c) for c in flat], device)
            result = score(img, txt, cfg["seed"])
            if name == main_model:
                report["prompt_ablation"][label] = result
            if label == main_template:
                report["backbone_ablation"][name] = {
                    **result, "parameters": sum(p.numel() for p in model.parameters()),
                    "embedding_size": img.shape[1], "image_ms": round(image_ms, 1)}
                short = name.split("/")[-1]
                np.savez(f"checkpoints/{short}_test.npz", images=img, texts=txt)  # used for the failure analysis
            t, i = result["text_to_image"], result["image_to_text"]
            print(f"{name.split('/')[-1]:24s} {label:16s} t2i R@1 {t['R@1']:.1f} {result['t2i_R@1_95ci']} R@5 {t['R@5']:.1f} "
                  f"R@10 {t['R@10']:.1f} | i2t R@1 {i['R@1']:.1f} R@5 {i['R@5']:.1f} R@10 {i['R@10']:.1f}", flush=True)
        del model
        torch.cuda.empty_cache()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / ("clip_demo.json" if args.demo else "clip.json")).write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
