"""Verify that the fitted ensemble can be used as a scikit-learn pipeline step."""

import numpy as np
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from src.spam_detector.ensemble import SoftVoting


def test_pipeline_returns_mean_probabilities():
    texts = ["встреча завтра", "акция скидка", "пришлите код"]
    labels = ["safe", "spam", "scam"]
    vectorizer = TfidfVectorizer()
    features = vectorizer.fit_transform(texts)
    voters = {
        "logistic": LogisticRegression().fit(features, labels),
        "bayes": MultinomialNB().fit(features, labels),
    }
    voting = SoftVoting(voters).fit(features, labels)
    pipeline = Pipeline([("tfidf", vectorizer), ("classifier", voting)])
    expected = np.mean([model.predict_proba(features) for model in voters.values()], axis=0)
    np.testing.assert_allclose(pipeline.predict_proba(texts), expected)
    np.testing.assert_array_equal(pipeline.predict(texts), voting.classes_[expected.argmax(axis=1)])
    weighted = SoftVoting(voters, weights=(4, 1)).fit(features, labels)
    expected_weighted = (4 * voters["logistic"].predict_proba(features)
                         + voters["bayes"].predict_proba(features)) / 5
    np.testing.assert_allclose(weighted.predict_proba(features), expected_weighted)
    with pytest.raises(ValueError, match="Invalid voting weights"):
        SoftVoting(voters, weights=(0, 0)).fit(features, labels)
    with pytest.raises(ValueError, match="Class order"):
        SoftVoting(voters).fit(features, ["safe", "spam", "spam"])
