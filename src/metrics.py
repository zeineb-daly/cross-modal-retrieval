"""Retrieval metrics. The same functions are used for every model."""
import numpy as np


def ranks_from_similarity(sim, caps_per_image=5):
    """sim[i, j] = similarity of image i and caption j.

    Captions caps_per_image*i ... caps_per_image*i + caps_per_image-1 describe image i.
    Returns the rank (1 = best) of the correct answer for both directions.
    Ties count against the model, so constant scores cannot look good.
    """
    n_img, n_cap = sim.shape
    assert n_cap == n_img * caps_per_image
    owner = np.arange(n_cap) // caps_per_image

    # text -> image: one correct image per caption
    positive = sim[owner, np.arange(n_cap)]
    t2i = (sim >= positive[None, :]).sum(axis=0)

    # image -> text: rank of the best of the 5 correct captions
    i2t = np.empty(n_img, dtype=np.int64)
    for i in range(n_img):
        correct = owner == i
        i2t[i] = 1 + (sim[i, ~correct] >= sim[i, correct].max()).sum()
    return i2t, t2i


def summarize(ranks):
    ranks = np.asarray(ranks)
    out = {f"R@{k}": 100 * float((ranks <= k).mean()) for k in (1, 5, 10)}
    out["MRR"] = float((1 / ranks).mean())
    out["MedR"] = float(np.median(ranks))
    return out


def evaluate(sim, caps_per_image=5):
    i2t, t2i = ranks_from_similarity(sim, caps_per_image)
    return {"image_to_text": summarize(i2t), "text_to_image": summarize(t2i)}


def mean_recall(result):
    """Average of the 6 recalls, used to choose the best epoch on validation."""
    return float(np.mean([r[f"R@{k}"] for r in result.values() for k in (1, 5, 10)]))
