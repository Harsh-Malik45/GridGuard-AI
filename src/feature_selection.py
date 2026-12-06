
import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin

from sklearn.feature_selection import mutual_info_classif


class CorrelationSelector(
    BaseEstimator,
    TransformerMixin
):

    def __init__(self, threshold=0.95):

        self.threshold = threshold


    def fit(self, X, y=None):

        X = np.asarray(X)

        self.n_features_in_ = X.shape[1]

        correlation = pd.DataFrame(X).corr().abs()

        selected = []

        for column in range(X.shape[1]):

            redundant = any(

                correlation.iloc[previous, column]
                > self.threshold

                for previous in selected

            )

            if not redundant:

                selected.append(column)

        self.selected_indices_ = np.array(

            selected,

            dtype=int

        )

        return self


    def transform(self, X):

        X = np.asarray(X)

        return X[:, self.selected_indices_]


    def get_support(self):

        mask = np.zeros(

            self.n_features_in_,

            dtype=bool

        )

        mask[self.selected_indices_] = True

        return mask


class AdaptiveMutualInformationSelector(
    BaseEstimator,
    TransformerMixin
):

    def __init__(
        self,
        k=60,
        random_state=42
    ):

        self.k = k

        self.random_state = random_state


    def fit(self, X, y):

        X = np.asarray(X)

        self.n_features_in_ = X.shape[1]

        self.scores_ = mutual_info_classif(

            X,

            y,

            random_state=self.random_state

        )

        k = min(
            self.k,
            X.shape[1]
        )

        self.selected_indices_ = np.sort(

            np.argsort(
                -self.scores_,
                kind="stable"
            )[:k]

        )

        return self


    def transform(self, X):

        X = np.asarray(X)

        return X[:, self.selected_indices_]


    def get_support(self):

        mask = np.zeros(

            self.n_features_in_,

            dtype=bool

        )

        mask[self.selected_indices_] = True

        return mask
