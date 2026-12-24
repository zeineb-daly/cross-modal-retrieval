# Cross-Modal Retrieval on Flickr8k

Final project, Computer Vision and Deep Learning (MESIIN595126), ESILV DIA 2 – Topic 5.
Author: Zeineb Daly

**Status:** baseline code ready. CLIP, ablations and failure analysis are not done yet.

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

## Metrics

Recall@1/5/10, MRR (mean reciprocal rank) and MedR (median rank), in both directions, on the 1,000 test images and their 5,000 captions.

## How to run

```bash
git clone https://github.com/zeineb-daly/cross-modal-retrieval.git
cd cross-modal-retrieval
bash run.sh          # full training, GPU recommended
bash run.sh --demo   # small subset, only checks that the code runs
```

The script installs the packages, downloads the data (1.1 GB), tests the metrics and trains the baseline.
On Google Colab, open `notebooks/01_baseline.ipynb`. The random seed is fixed in `configs/baseline.json`.

## References

- M. Hodosh, P. Young, J. Hockenmaier, *Framing Image Description as a Ranking Task*, JAIR 47, 2013 (dataset).
- A. Radford et al., *Learning Transferable Visual Models From Natural Language Supervision*, ICML 2021 (CLIP).
- Dataset files: https://github.com/jbrownlee/Datasets
- The code was written with the help of an AI assistant (Claude).
