from pathlib import Path
import hashlib

import numpy as np
import pandas as pd
from scipy.linalg import null_space
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.impute import SimpleImputer
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, PowerTransformer, StandardScaler

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "fertilizer_recommendation.csv"
LOCK = ROOT / "classical" / "split.npz"
SEED = 42
FINAL_SEEDS = (42, 43, 44, 45, 46)
TARGET = "Recommended_Fertilizer"


class NumericTransform(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        self.skewed_ = np.flatnonzero(pd.DataFrame(X).skew().abs().to_numpy() > 0.75)
        self.power_ = PowerTransformer(standardize=False)
        if self.skewed_.size:
            self.power_.fit(X[:, self.skewed_])
        return self

    def transform(self, X):
        values = X.copy()
        if self.skewed_.size:
            values[:, self.skewed_] = self.power_.transform(values[:, self.skewed_])
        return values


class MixedReducer(BaseEstimator, TransformerMixin):
    def __init__(self, initial_pca=True):
        self.initial_pca = initial_pca

    def fit(self, X, y):
        self.pca_ = PCA(n_components=0.99, svd_solver="full").fit(X) if self.initial_pca else None
        principal = self.pca_.transform(X) if self.pca_ else X
        self.lda_ = LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto").fit(principal, y)
        dimensions = principal.shape[1]
        mapped = self.lda_.transform(np.eye(dimensions))
        origin = self.lda_.transform(np.zeros((1, dimensions)))
        self.directions_ = null_space((mapped - origin).T)
        self.residual_ = PCA(n_components=8 - len(self.lda_.classes_) + 1).fit(
            principal @ self.directions_
        )
        return self

    def transform(self, X):
        principal = self.pca_.transform(X) if self.pca_ else X
        return np.column_stack((
            self.lda_.transform(principal),
            self.residual_.transform(principal @ self.directions_),
        ))


def preprocess(X):
    numeric = X.select_dtypes(include="number").columns.tolist()
    category = X.columns.difference(numeric).tolist()
    return ColumnTransformer([
        ("numeric", make_pipeline(SimpleImputer(), NumericTransform(), StandardScaler()), numeric),
        ("category", make_pipeline(SimpleImputer(strategy="most_frequent"),
                                   OneHotEncoder(handle_unknown="ignore", sparse_output=False)), category),
    ])


def projection(X, name):
    reducers = {
        "PCA": PCA(n_components=8, svd_solver="full"),
        "LDA": LinearDiscriminantAnalysis(solver="eigen", shrinkage="auto"),
        "PCA+LDA": MixedReducer(),
        "LDA+PCA": MixedReducer(initial_pca=False),
    }
    return make_pipeline(preprocess(X), reducers[name], MinMaxScaler((0, np.pi), clip=True))


def folds(y, repeats=2):
    return list(RepeatedStratifiedKFold(n_splits=5, n_repeats=repeats, random_state=SEED)
                .split(np.zeros(len(y)), y))


def subset(y, size):
    if size >= len(y):
        return np.arange(len(y))
    rows, _ = train_test_split(np.arange(len(y)), train_size=size, stratify=y, random_state=SEED)
    return np.sort(rows)


def load():
    raw = pd.read_csv(DATA)
    frame = raw.drop_duplicates().dropna(subset=[TARGET]).reset_index(drop=True)
    names, y = np.unique(frame[TARGET].to_numpy(dtype=str), return_inverse=True)
    digest = hashlib.sha256(DATA.read_bytes()).hexdigest()
    if LOCK.exists():
        with np.load(LOCK) as saved:
            if saved["dataset_sha256"].item() != digest:
                raise ValueError("The dataset differs from the locked split.")
            train, test = saved["train"], saved["test"]
            validation = [(np.flatnonzero(~np.isin(np.arange(len(train)), row)), row)
                          for row in saved["validation"]]
    else:
        train, test = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=SEED)
        validation = folds(y[train])
        np.savez_compressed(LOCK, dataset_sha256=digest, train=train, test=test,
                            validation=np.stack([holdout for _, holdout in validation]))
    return frame.drop(columns=TARGET), y, names, train, test, validation, len(raw) - len(frame)

