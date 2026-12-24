"""Train the baseline on the train split, choose the epoch on val, report on test."""
import argparse
import json
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.data import build_vocab, encode, load_images, load_split
from src.metrics import evaluate, mean_recall
from src.model import DualEncoder, contrastive_loss


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def to_float(images, mean, std):
    return (images.permute(0, 3, 1, 2).float() / 255 - mean) / std


def augment(images, crop):
    """Random crop and horizontal flip, different for every image."""
    n, size = len(images), images.shape[1]
    top = torch.randint(0, size - crop + 1, (n,), device=images.device)
    left = torch.randint(0, size - crop + 1, (n,), device=images.device)
    grid = torch.arange(crop, device=images.device)
    cols = left[:, None] + grid
    flip = torch.rand(n, device=images.device) < 0.5
    cols = torch.where(flip[:, None], cols.flip(1), cols)
    rows = top[:, None] + grid
    batch = torch.arange(n, device=images.device)[:, None, None]
    return images[batch, rows[:, :, None], cols[:, None, :]]


def center_crop(images, crop):
    m = (images.shape[1] - crop) // 2
    return images[:, m:m + crop, m:m + crop]


@torch.no_grad()
def similarity(model, images, ids, mean, std, crop, batch=250):
    model.eval()
    img = torch.cat([model.image(to_float(center_crop(b, crop), mean, std)) for b in images.split(batch)])
    txt = torch.cat([model.text(b) for b in ids.split(batch)])
    return (img @ txt.T).float().cpu().numpy()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/baseline.json")
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", default="results")
    parser.add_argument("--demo", action="store_true", help="tiny subset, to check that the code runs")
    args = parser.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    set_seed(cfg["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    Path("checkpoints").mkdir(exist_ok=True)

    images, captions = {}, {}
    for split in ("train", "val", "test"):
        names, caps = load_split(args.data, split)
        if args.demo:
            n = 256 if split == "train" else 100
            names, caps = names[:n], caps[:n]
        images[split] = torch.from_numpy(load_images(args.data, names, cfg["image_size"], split)).to(device)
        captions[split] = caps
    vocab = build_vocab(captions["train"], cfg["min_word_count"])
    ids = {s: torch.from_numpy(encode([c for five in captions[s] for c in five], vocab, cfg["max_words"])).to(device)
           for s in captions}
    pixels = images["train"].float() / 255 if args.demo else images["train"][::4].float() / 255
    mean, std = pixels.mean(dim=(0, 1, 2)).view(3, 1, 1), pixels.std(dim=(0, 1, 2)).view(3, 1, 1)
    del pixels

    model = DualEncoder(len(vocab) + 2, cfg["embed_dim"], cfg["word_dim"], cfg["dropout"]).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    epochs = 2 if args.demo else cfg["epochs"]
    n_train = len(images["train"])
    steps = n_train // cfg["batch_size"]
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg["lr"], total_steps=epochs * steps, pct_start=0.1)
    print(f"device {device} | {n_train} training images | vocabulary {len(vocab)} words | {n_params:,} parameters")

    history, best, best_epoch, start = [], -1.0, 0, time.time()
    ckpt = Path("checkpoints/baseline_demo.pt" if args.demo else "checkpoints/baseline.pt")
    for epoch in range(1, epochs + 1):
        model.train()
        order, total = torch.randperm(n_train, device=device), 0.0
        for s in range(steps):
            idx = order[s * cfg["batch_size"]:(s + 1) * cfg["batch_size"]]
            cap = idx * 5 + torch.randint(0, 5, (len(idx),), device=device)  # one of the 5 captions
            x = to_float(augment(images["train"][idx], cfg["crop_size"]), mean, std)
            loss = contrastive_loss(model(x, ids["train"][cap]))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.item()
        val = mean_recall(evaluate(similarity(model, images["val"], ids["val"], mean, std, cfg["crop_size"])))
        history.append({"epoch": epoch, "loss": total / steps, "val_mean_recall": val})
        print(f"epoch {epoch:2d}  loss {total / steps:.3f}  val mean recall {val:.2f}%", flush=True)
        if val > best:
            best, best_epoch = val, epoch
            torch.save({"model": model.state_dict(), "vocab": vocab, "mean": mean.cpu(), "std": std.cpu(), "config": cfg}, ckpt)
        elif epoch - best_epoch >= cfg["patience"]:
            print("early stopping")
            break
    train_time = time.time() - start

    # the test split is used only here, once, with the epoch chosen on validation
    model.load_state_dict(torch.load(ckpt, map_location=device)["model"])
    result = evaluate(similarity(model, images["test"], ids["test"], mean, std, cfg["crop_size"]))
    report = {"model": "baseline: CNN + GRU from scratch", "demo": args.demo, "test_images": len(images["test"]),
              "best_epoch": best_epoch, "parameters": n_params, "train_seconds": round(train_time, 1),
              "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
              "test": result, "history": history, "config": cfg}
    name = "baseline_demo" if args.demo else "baseline"
    (out / f"{name}.json").write_text(json.dumps(report, indent=2))
    fig, ax = plt.subplots(1, 2, figsize=(9, 3))
    for a, key, label in zip(ax, ("loss", "val_mean_recall"), ("training loss", "validation mean recall [%]")):
        a.plot([h["epoch"] for h in history], [h[key] for h in history])
        a.axvline(best_epoch, color="grey", ls="--", lw=1)
        a.set_xlabel("epoch")
        a.set_ylabel(label)
    fig.tight_layout()
    fig.savefig(out / f"{name}_curves.png", dpi=130)

    print(f"\nbest epoch {best_epoch}, trained in {train_time:.0f} s. Test set ({len(images['test'])} images):")
    for direction, m in result.items():
        print(f"{direction:14s} R@1 {m['R@1']:5.1f}  R@5 {m['R@5']:5.1f}  R@10 {m['R@10']:5.1f}  MRR {m['MRR']:.3f}  MedR {m['MedR']:.1f}")


if __name__ == "__main__":
    main()
