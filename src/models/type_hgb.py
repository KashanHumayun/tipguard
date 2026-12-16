"""SO-HGB type classifier (A13 arm): HistGradientBoosting (depth 3, lr 0.05, 200 iterations) on exp05 descriptors + 5 nm/px flag,
trained on official-train degraded scans (onset + lags 0/25/50/100) plus synthTrain/synthTrain2 descriptors. Same interface
as classifier.TypeClassifier: predict_proba(desc, pitch) -> probabilities of classes 1..4."""
import numpy as np


class HGBTypeClassifier:
    def __init__(self, model):
        self.model = model
        assert list(model.classes_) == [1, 2, 3, 4], model.classes_

    def predict_proba(self, desc, pitch):
        d = np.atleast_2d(np.asarray(desc, dtype=np.float64))
        x = np.concatenate([d, np.full((d.shape[0], 1), float(pitch == 5.0))], axis=1)
        return self.model.predict_proba(x)[0]
