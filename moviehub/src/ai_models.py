from typing import List, Tuple
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors
from sklearn.cluster import KMeans
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import Normalizer
import numpy as np


class TfidfKnnRecommender:
    def __init__(self, n_neighbors: int = 10):
        self.n_neighbors = n_neighbors
        self.vectorizer = TfidfVectorizer(stop_words='english')
        self.normalizer = Normalizer(copy=False)
        self.nn = NearestNeighbors(n_neighbors=n_neighbors, metric='cosine')
        self.fitted = False
        self._df: pd.DataFrame | None = None
        self._matrix = None

    def _textify(self, df: pd.DataFrame) -> List[str]:
        return (df['title'].astype(str) + ' ' + df['genres'].astype(str)).tolist()

    def fit(self, df: pd.DataFrame) -> None:
        self._df = df.reset_index(drop=True)
        texts = self._textify(self._df)
        X = self.vectorizer.fit_transform(texts)
        X = self.normalizer.fit_transform(X)
        self._matrix = X
        self.nn.fit(X)
        self.fitted = True

    def recommend_similar(self, title: str, top_k: int = 10) -> pd.DataFrame:
        assert self.fitted and self._df is not None and self._matrix is not None
        # find index by fuzzy exact/startswith search
        title_l = title.lower().strip()
        idx = None
        for i, t in enumerate(self._df['title'].astype(str)):
            tl = t.lower().strip()
            if tl == title_l or tl.startswith(title_l):
                idx = i
                break
        if idx is None:
            idx = 0
        distances, indices = self.nn.kneighbors(self._matrix[idx], n_neighbors=min(top_k+1, len(self._df)))
        rec_indices = [i for i in indices.flatten().tolist() if i != idx][:top_k]
        recs = self._df.iloc[rec_indices].copy()
        recs['similarity'] = 1.0 - distances.flatten()[1:len(rec_indices)+1]
        return recs


def cluster_movies(df: pd.DataFrame, n_clusters: int = 8) -> Tuple[pd.DataFrame, KMeans]:
    texts = (df['title'].astype(str) + ' ' + df['genres'].astype(str)).tolist()
    vectorizer = TfidfVectorizer(stop_words='english')
    X = vectorizer.fit_transform(texts)
    km = KMeans(n_clusters=n_clusters, n_init='auto', random_state=42)
    labels = km.fit_predict(X)
    out = df.copy()
    out['cluster'] = labels
    return out, km
