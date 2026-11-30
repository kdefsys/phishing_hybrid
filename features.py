import math
import re
from collections import Counter
from typing import List, Tuple
from urllib.parse import urlparse

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler


SHORTENERS = {
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "buff.ly",
}
BRAND_TOKENS = ("paypal", "microsoft", "google", "apple", "amazon", "outlook")
SUSPICIOUS_TERMS = (
    "login", "verify", "account", "update", "secure", "billing", "confirm",
    "password", "urgent", "suspend", "payment", "signin", "wallet",
)
PRESSURE_TERMS = (
    "urgent", "immediately", "today", "suspend", "limited", "last hours",
    "verify", "action required", "ahora", "urgente", "inmediatamente",
)
URL_RE = re.compile(r"(?i)\b(?:https?://|www\.)[^\s<>\"']+")
IP_RE = re.compile(r"^(?:\d{1,3}\.){3}\d{1,3}$")


def shannon_entropy(value: str) -> float:
    if not value:
        return 0.0
    counts = Counter(value)
    length = len(value)
    return -sum((count / length) * math.log2(count / length) for count in counts.values())


def _url_features(value: str) -> List[float]:
    url = value.strip().split()[0] if value.strip() else ""
    candidate = url if "://" in url else "http://" + url
    scheme = ""
    try:
        parsed = urlparse(candidate)
        scheme = parsed.scheme
        host = (parsed.hostname or "").lower()
        path = (parsed.path or "").lower()
        query = parsed.query or ""
    except ValueError:
        host, path, query = "", "", ""
    labels = [part for part in host.split(".") if part]
    is_ip = bool(IP_RE.match(host))
    has_punycode = "xn--" in host
    suspicious_path = any(term in path for term in SUSPICIOUS_TERMS)
    suspicious_host = any(term in host for term in SUSPICIOUS_TERMS)
    shortener = host in SHORTENERS
    brand_lookalike = any(
        re.search(rf"{brand}[-_]?(?:login|verify|secure|account)", host)
        or re.search(rf"{brand}[0-9]", host)
        or (brand in host and host != f"{brand}.com")
        for brand in BRAND_TOKENS
    )
    return [
        min(len(url), 2048) / 2048.0,
        shannon_entropy(url) / 8.0,
        float(host.count(".")),
        float(max(len(labels) - 2, 0)),
        float(sum(char.isdigit() for char in url)),
        float(url.count("-")),
        float(sum(char in "@%_=&?+" for char in url)),
        float(is_ip),
        float(shortener),
        float(has_punycode),
        float(suspicious_path),
        float(suspicious_host),
        float("@" in url),
        float(bool(scheme and scheme.lower() != "https")),
        float(len(query)),
        float(sum(char.isdigit() for char in host)),
        float(len(path.split("/")) - 1),
        float(url.count("//")),
        float(brand_lookalike),
    ]


def _text_features(text: str) -> List[float]:
    lowered = text.lower()
    words = re.findall(r"\b[\w'-]+\b", lowered)
    return [
        min(len(text), 10000) / 10000.0,
        min(len(words), 2000) / 2000.0,
        float(len(URL_RE.findall(text))),
        float(sum(char.isupper() for char in text)),
        float(text.count("!")),
        float(text.count("$")),
        float(text.count("%")),
        float(sum(term in lowered for term in PRESSURE_TERMS)),
        float(any(tag in lowered for tag in ("<script", "iframe", "form"))),
        float(len(set(words)) / max(len(words), 1)),
        float(text.count("\n")),
        float(sum(char.isdigit() for char in text)),
    ]


class HybridFeatureBuilder:
    """Ajusta los vocabularios de texto y los escaladores solo con los datos de entrenamiento."""

    def __init__(self, text_max_features: int, url_max_features: int) -> None:
        self.text_vectorizer = TfidfVectorizer(
            lowercase=True, strip_accents="unicode", ngram_range=(1, 2),
            max_features=text_max_features, min_df=1, sublinear_tf=True,
        )
        self.url_vectorizer = TfidfVectorizer(
            analyzer="char", lowercase=True, ngram_range=(3, 5),
            max_features=url_max_features, min_df=1, sublinear_tf=True,
        )
        self.text_scaler = StandardScaler()
        self.url_scaler = StandardScaler()
        self._fitted = False

    @staticmethod
    def _values(frame: pd.DataFrame) -> Tuple[List[str], List[str], np.ndarray, np.ndarray]:
        texts = frame["text"].fillna("").astype(str).tolist()
        urls = frame["url"].fillna("").astype(str).tolist()
        text_numeric = np.asarray([_text_features(text) for text in texts], dtype=np.float32)
        url_numeric = np.asarray([_url_features(url) for url in urls], dtype=np.float32)
        return texts, urls, text_numeric, url_numeric

    def fit(self, train_frame: pd.DataFrame) -> "HybridFeatureBuilder":
        texts, urls, text_numeric, url_numeric = self._values(train_frame)
        self.text_vectorizer.fit([value or "__empty_email__" for value in texts])
        self.url_vectorizer.fit([value or "__missing_url__" for value in urls])
        self.text_scaler.fit(text_numeric)
        self.url_scaler.fit(url_numeric)
        self._fitted = True
        return self

    def transform(self, frame: pd.DataFrame) -> Tuple[csr_matrix, csr_matrix, np.ndarray]:
        if not self._fitted:
            raise RuntimeError("HybridFeatureBuilder debe ajustarse con train antes de transformar.")
        texts, urls, text_numeric, url_numeric = self._values(frame)
        text_sparse = self.text_vectorizer.transform([value or "__empty_email__" for value in texts])
        url_sparse = self.url_vectorizer.transform([value or "__missing_url__" for value in urls])
        text_scaled = self.text_scaler.transform(text_numeric)
        url_scaled = self.url_scaler.transform(url_numeric)
        x_text = hstack([text_sparse, csr_matrix(text_scaled)], format="csr", dtype=np.float32)
        x_url = hstack([url_sparse, csr_matrix(url_scaled)], format="csr", dtype=np.float32)
        anomaly_features = np.concatenate([text_scaled, url_scaled], axis=1).astype(np.float32)
        return x_text, x_url, anomaly_features

    def fit_transform_train(self, train_frame: pd.DataFrame) -> Tuple[csr_matrix, csr_matrix, np.ndarray]:
        self.fit(train_frame)
        return self.transform(train_frame)
