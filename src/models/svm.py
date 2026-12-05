"""Context-free TF-IDF + LinearSVC with one persisted pipeline."""
from dataclasses import asdict, dataclass
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.data import LABEL_NAMES

# 保留单字符词、原始缩写片段和标点；不重建或改写原始句子。
TOKEN_PATTERN = r"(?u)\w+(?:['’]\w+)*|[^\w\s]"
SEED = 42
C_VALUES = (0.1, 1.0, 10.0)
NGRAM_VALUES = ((1, 1), (1, 2))
WEIGHT_VALUES = (None, "balanced")


@dataclass(frozen=True)
class SVMConfig:
    C: float = 1.0
    ngram_range: tuple = (1, 2)
    class_weight: str | None = None
    lowercase: bool = True
    min_df: int = 2
    max_df: float = 1.0
    max_features: int | None = None
    sublinear_tf: bool = True
    stop_words: str | None = None
    random_state: int = SEED
    max_iter: int = 10000
    token_pattern: str = TOKEN_PATTERN


def build_pipeline(config=SVMConfig()):
    options = asdict(config)
    classifier = {key: options.pop(key) for key in ("C", "class_weight", "random_state", "max_iter")}
    return Pipeline([("tfidf", TfidfVectorizer(**options)), ("svm", LinearSVC(**classifier))])


def predict(pipeline, texts):
    texts = list(texts)
    if not texts or any(not isinstance(text, str) or not text.strip() for text in texts):
        raise ValueError("Provide at least one nonempty text string")
    return pipeline.predict(texts)


def save_model(path, pipeline, config, metadata):
    joblib.dump({"pipeline": pipeline, "label_names": LABEL_NAMES,
                 "config": asdict(config), "metadata": metadata}, path)


def load_model(path):
    """Only load locally trusted joblib artifacts."""
    bundle = joblib.load(path)
    if tuple(bundle["label_names"]) != LABEL_NAMES:
        raise ValueError("Model label mapping differs from project mapping")
    return bundle
