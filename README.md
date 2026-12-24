# Cross-Modal Retrieval on Flickr8k

Final project, Computer Vision and Deep Learning (MESIIN595126), ESILV DIA 2 – Topic 5.
Author: Zeineb Daly

**Status:** baseline, CLIP and the two ablations are done. The failure analysis is not done yet.

## Task

Given a caption, find the matching image, and given an image, find a matching caption.
A small model trained from scratch (baseline) is compared with CLIP on the same test images and with the same metrics.

## Dataset

Flickr8k: 8,091 photos with 5 captions each. The official splits are used: 6,000 training, 1,000 validation and 1,000 test images.
It is small enough to train a model from scratch on one free GPU, and its captions describe everyday scenes.

Licence: the captions are reported as CC BY 3.0 ([source](https://github.com/apple/corenet/blob/main/corenet/data/datasets/multi_modal_img_text/flickr.py)).
The photos come from Flickr, belong to their authors and are used here for research only, so they are not in this repository.

## Baseline

- Image encoder: a small residual CNN (112 × 112 input), trained from scratch.
- Text encoder: word embeddings and a bidirectional GRU, trained from scratch. The vocabulary comes from the training captions only.
- Loss: symmetric contrastive loss, as in CLIP.
- The best epoch is chosen on the validation set. The test set is used once, at the end.

## Improvement: CLIP and FAISS

- CLIP ViT-B/32 (OpenAI weights) is used zero-shot: nothing is trained on Flickr8k.
- The image vectors are stored in a FAISS index (`IndexFlatIP`, exact cosine search).
- The main setting (ViT-B/32, caption without template) was fixed before looking at the test results.

## Metrics

Recall@1/5/10, MRR (mean reciprocal rank) and MedR (median rank), in both directions, on the 1,000 test images and their 5,000 captions.

## Results

Test set: 1,000 images and 5,000 captions.

| Model | Direction | R@1 | R@5 | R@10 | MRR | MedR |
|---|---|---|---|---|---|---|
| Baseline | image → text | 6.6 | 19.0 | 27.5 | 0.136 | 38.5 |
| Baseline | text → image | 5.2 | 17.0 | 26.4 | 0.122 | 36.5 |
| CLIP ViT-B/32 | image → text | 69.9 | 92.0 | 95.9 | 0.794 | 1 |
| CLIP ViT-B/32 | text → image | 54.5 | 80.6 | 88.7 | 0.662 | 1 |

A random ranking gives about 1% for R@10. The best validation epoch is 50 out of 60.

![Baseline and CLIP](figures/baseline_vs_clip.png)

CLIP is far better, but it was pre-trained on 400 million image-text pairs and the baseline only saw 6,000 images.
Its training data is not public, so some Flickr8k photos may have been part of it.

## Ablation studies

Text → image. The interval is a 95% bootstrap over the test images.

| Ablation 1: template (ViT-B/32) | R@1 | 95% interval | R@10 |
|---|---|---|---|
| caption only | 54.5 | 52.3 – 56.7 | 88.7 |
| "a photo of …" | 55.4 | 53.3 – 57.5 | 89.0 |
| "a photo showing …" | 53.4 | 51.1 – 55.7 | 88.3 |
| "a drawing of …" | 50.9 | 48.6 – 53.2 | 87.0 |

The captions are already full sentences, so a photo template changes R@1 by about 1 point only, inside the intervals.
A wrong template ("a drawing of") lowers the result by 3.6 points.

| Ablation 2: backbone (caption only) | R@1 | 95% interval | R@10 | Parameters | Time per image (T4) |
|---|---|---|---|---|---|
| ViT-B/32 | 54.5 | 52.3 – 56.7 | 88.7 | 151 M | 9.8 ms |
| ViT-B/16 | 56.5 | 54.5 – 58.8 | 90.7 | 150 M | 17.9 ms |
| ViT-L/14 | 61.4 | 59.4 – 63.6 | 92.5 | 428 M | 57.4 ms |

The backbone matters more than the template: ViT-L/14 gains 6.9 points but is about 6 times slower per image (loading included).

![Ablations](figures/ablations.png)

### Training curves of the baseline

![Training curves](results/baseline_curves.png)

## How to run

```bash
git clone https://github.com/zeineb-daly/cross-modal-retrieval.git
cd cross-modal-retrieval
bash run.sh          # full training, GPU recommended
bash run.sh --demo   # small subset, only checks that the code runs
```

The script installs the packages, downloads the data (1.1 GB), tests the metrics, trains the baseline (about 10 minutes on a Tesla T4) and evaluates CLIP (a few minutes).
On Google Colab, open `notebooks/01_baseline.ipynb`, then `notebooks/02_clip.ipynb`. The random seed is fixed in `configs/baseline.json`.

## References

- M. Hodosh, P. Young, J. Hockenmaier, *Framing Image Description as a Ranking Task*, JAIR 47, 2013 (dataset).
- A. Radford et al., *Learning Transferable Visual Models From Natural Language Supervision*, ICML 2021 (CLIP).
- Dataset files: https://github.com/jbrownlee/Datasets
- The code was written with the help of an AI assistant (Claude).
