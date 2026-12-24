# Cross-Modal Retrieval on Flickr8k

Final project, Computer Vision and Deep Learning (MESIIN595126), ESILV DIA 2 – Topic 5.
Author: Zeineb Daly

**Status:** baseline, CLIP, ablations and failure analysis are done. Lessons learned and contributions are still to be written.

## Task

Given a caption, find the matching image, and given an image, find a matching caption.
A small model trained from scratch (baseline) is compared with CLIP on the same test images and with the same metrics.

**Link with the course.** The project puts these slides into practice (R. He, *Lecture 3: From Images to Language and Time*):

- Slide 35, *Retrieval with CLIP: Both Directions*: text → image and image → text search in the same space. This is exactly the task studied here.
- Slide 36, *Failure 1: Counting and Spatial Relations*: one vector per image cannot keep exact counts. Failure case 3 (six children) tests this.
- Slide 37, *Failure 2: Composition and Negation*: CLIP partly behaves like a bag of words. Failure case 14 (spectators or racers) is an example.
- Slide 25, *The Contrastive Loss (InfoNCE)*: the loss used to train the baseline.
- Slide 32, *Prompt Templates Matter*: the starting point of ablation 1.

## Dataset

Flickr8k: 8,091 photos with 5 captions each. The official splits are used: 6,000 training, 1,000 validation and 1,000 test images.
It is small enough to train a model from scratch on one free GPU, and its captions describe everyday scenes.

Licence: the captions are reported as CC BY 3.0 ([source](https://github.com/apple/corenet/blob/main/corenet/data/datasets/multi_modal_img_text/flickr.py)).
The photos come from Flickr, belong to their authors and are used here for research only. The dataset is not in this repository; only a few small photos appear in the failure figure.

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
Recall@K is the share of queries with at least one correct result in the top K, as usual in image-caption retrieval. Slide 17 of Lecture 3 defines it as the share of relevant items found. Both are the same for text → image (one correct image), but not for image → text (five correct captions).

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

Slide 32 of Lecture 3 says that the prompt can change the accuracy of classification by several points. Here the captions are already full sentences, so a photo template changes R@1 by about 1 point only, inside the intervals.
A wrong template ("a drawing of") lowers the result by 3.6 points.

| Ablation 2: backbone (caption only) | R@1 | 95% interval | R@10 | Parameters | Time per image (T4) |
|---|---|---|---|---|---|
| ViT-B/32 | 54.5 | 52.3 – 56.7 | 88.7 | 151 M | 9.8 ms |
| ViT-B/16 | 56.5 | 54.5 – 58.8 | 90.7 | 150 M | 17.9 ms |
| ViT-L/14 | 61.4 | 59.4 – 63.6 | 92.5 | 428 M | 57.4 ms |

The backbone matters more than the template: ViT-L/14 gains 6.9 points but is about 6 times slower per image (loading included).

![Ablations](figures/ablations.png)

## Failure cases

CLIP ViT-B/32 does not rank the correct image first for 2,276 of the 5,000 captions. In 57% of these failures, the correct image is still in the top 5.

**Selection.** 20 failures were drawn at random with a fixed seed (`results/failure_sample.json`). Five of them were then chosen because they show different problems.
**Test.** To check each explanation, one detail of the caption is changed and the rank of the correct image is measured again (`results/failure_tests.json`).

![Five failure cases](figures/five_failures.jpg)

| Case | Query | Rank ViT-B/32 | Rank ViT-L/14 |
|---|---|---|---|
| 1 | original: a man carrying a sign that says free hug along the sidewalk | 7 | 4 |
| | without the text: a man carrying a sign along the sidewalk | 28 | 12 |
| | a man holding up a sign that says free hugs | 3 | 1 |
| 3 | original: six small children sitting at a desk | 2 | 1 |
| | without the number: small children sitting at a desk | 2 | 2 |
| 7 | original: person in gray jacket and blue pants balancing board on handrail | 39 | 4 |
| | the same + "in the snow at night" | 1 | 1 |
| 14 | original: a line of spectators at a race | 4 | 5 |
| | a line of people watching a race from a field | 1 | 1 |
| 17 | original: a boy and girl playing with buckets in a lawn sprinkler | 117 | 3 |
| | a boy and girl playing with buckets | 107 | 4 |
| | the same + "on the grass near the beach" | 20 | 1 |

**Case 1, text in the image.** CLIP returns another man with a sign, but the words on it are different. The words help (without them the rank falls from 7 to 28), but not enough to beat a similar street scene. Possible fix: a larger model, or an OCR score added to the similarity.

**Case 3, counting.** The caption says six children and the first image shows four. Removing "six" does not change the rank with ViT-B/32, so the number has almost no effect. ViT-L/14 finds the correct image. Possible fix: a larger model, or an object detector that counts people to re-rank the top results.

**Case 7, missing information in the caption.** The photo shows a snowboarder at night, but the caption only says "board" and "handrail". CLIP returns a skateboarder, which fits the sentence. With "in the snow at night" the rank goes from 39 to 1, so the caption is the problem more than the model. Possible fix: use several captions for each image, or ask the user for more details.

**Case 14, who does what.** The query is about the spectators, but CLIP returns the racers. The word "race" attracts images of a race, and the role of the people is lost. ViT-L/14 fails too (rank 5), so a larger model is not enough. Describing the action ("watching a race") gives rank 1. Possible fix: re-rank the top 10 with a model that compares the image and the sentence together.

**Case 17, wrong detail and difficult image.** No lawn sprinkler can be seen in the photo, and the first results show children playing with water on grass. But removing the sprinkler only moves the rank from 117 to 107, so the caption is not the only cause: the children are small and dark against a bright beach. ViT-L/14 finds the image at rank 3. Possible fix: a larger model with smaller patches, and cleaner captions.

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
