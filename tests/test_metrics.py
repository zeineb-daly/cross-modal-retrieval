"""python -m tests.test_metrics"""
import numpy as np

from src.metrics import evaluate, ranks_from_similarity

# 2 images, 2 captions each, checked by hand
sim = np.array([[.9, .1, .5, .2],
                [.3, .4, .8, .3]])
i2t, t2i = ranks_from_similarity(sim, caps_per_image=2)
assert i2t.tolist() == [1, 1]
assert t2i.tolist() == [1, 2, 1, 1]

perfect = np.repeat(np.eye(50), 5, axis=1)
assert evaluate(perfect)["text_to_image"]["R@1"] == 100
constant = np.ones((50, 250))  # a useless model must not get a good score
assert evaluate(constant)["text_to_image"]["R@10"] == 0
rand = evaluate(np.random.RandomState(0).rand(1000, 5000))
assert abs(rand["text_to_image"]["R@10"] - 1.0) < 0.6
print("metrics OK, random scores give:", rand)
