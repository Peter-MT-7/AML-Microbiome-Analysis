"""Train-only preprocessing (prevalence filter + standardisation)."""
import numpy as np
from sklearn.preprocessing import StandardScaler


class TrainOnlyPreprocessor:
    def __init__(self, min_prevalence=0.0):
        self.min_prevalence = min_prevalence

    def fit(self, X):
        if self.min_prevalence > 0:
            self.keep_ = (X > 0).mean(axis=0) >= self.min_prevalence
            if not self.keep_.any():
                raise ValueError("Prevalence filter removed all features")
        else:
            self.keep_ = np.ones(X.shape[1], dtype=bool)
        self.scaler_ = StandardScaler().fit(X[:, self.keep_])
        return self

    def transform(self, X):
        return self.scaler_.transform(X[:, self.keep_])
