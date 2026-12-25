"""Soft voting over classifiers trained on the same TF-IDF features."""

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted


class SoftVoting(ClassifierMixin, BaseEstimator):
    def __init__(self, models):
        self.models = models

    def fit(self, features, labels):
        """Bind fitted voters to a common feature space and class order."""
        for model in self.models.values():
            check_is_fitted(model)
            if model.n_features_in_ != features.shape[1]:
                raise ValueError("Feature dimensions differ between classifiers")
        classes = np.unique(labels)
        if any(not np.array_equal(model.classes_, classes) for model in self.models.values()):
            raise ValueError("Class order differs between classifiers")
        self.classes_ = classes
        self.n_features_in_ = features.shape[1]
        return self

    def predict_proba(self, features):
        check_is_fitted(self)
        scores = [model.predict_proba(features) for model in self.models.values()]
        return np.mean(scores, axis=0)

    def predict(self, features):
        return self.classes_[self.predict_proba(features).argmax(axis=1)]
