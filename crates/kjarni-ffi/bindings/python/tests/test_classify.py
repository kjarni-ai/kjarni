import unittest

from _support import TempDir  # noqa: F401  (puts the package on sys.path)
from kjarni import Classifier

TEXTS = [
    "I love this product, it's absolutely amazing!",
    "Worst purchase of my life.",
    "It is fine I guess.",
    "Quick delivery, but the colour is not what the photos showed and setup took ages.",
]


class ClassifyBatchTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.classifier = Classifier(model="distilbert-sentiment", quiet=True)

    def test_batch_matches_classifying_each_text_alone(self):
        batch = self.classifier.classify_batch(TEXTS)
        self.assertEqual(len(batch), len(TEXTS))
        for text, b in zip(TEXTS, batch):
            single = self.classifier.classify(text)
            self.assertEqual(b.label, single.label, text)
            self.assertAlmostEqual(b.score, single.score, places=5, msg=text)
            self.assertEqual([l for l, _ in b.all_scores], [l for l, _ in single.all_scores])

    def test_empty_batch(self):
        self.assertEqual(self.classifier.classify_batch([]), [])

    def test_sentiment(self):
        labels = [r.label for r in self.classifier.classify_batch(TEXTS[:2])]
        self.assertEqual(labels, ["POSITIVE", "NEGATIVE"])


class ZeroShotLabelsTest(unittest.TestCase):
    """With a zero-shot model, labels= gives the labels to choose from. Scores are
    transformers 4.57's zero-shot pipeline with cross-encoder/nli-MiniLM2-L6-H768."""

    def test_labels_are_the_choices(self):
        c = Classifier(model="minilm-zeroshot", labels=["sizing", "shipping", "price", "quality"], quiet=True)
        r = c.classify("Arrived two weeks late and the box was crushed.")
        want = [("shipping", 0.496644), ("price", 0.215547), ("quality", 0.178925), ("sizing", 0.108884)]
        self.assertEqual([l for l, _ in r.all_scores], [l for l, _ in want])
        for (_, got), (label, score) in zip(r.all_scores, want):
            self.assertAlmostEqual(got, score, delta=1e-4, msg=label)

    def test_multi_label(self):
        c = Classifier(
            model="minilm-zeroshot",
            labels=["sizing", "shipping", "price", "quality", "customer service"],
            multi_label=True,
            quiet=True,
        )
        r = c.classify("I emailed support three times and nobody answered.")
        self.assertEqual(r.label, "customer service")
        self.assertAlmostEqual(r.score, 0.844133, delta=1e-4)


if __name__ == "__main__":
    unittest.main()
