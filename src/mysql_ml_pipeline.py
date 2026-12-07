"""Fold-fitted SQL-only representations and classifiers for the five-class study."""
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import LinearSVC

from mysql_release_features import extract_features
from superviz_observed_parameters import masked_text


VIEWS = ("structure", "structure_tfidf")
MODELS = ("logistic", "linear_svc", "random_forest")
FEATURE_KEYS = frozenset(key for key in extract_features("SELECT 1") if not key.startswith("qa_"))
FORMAT_FEATURES = frozenset({
    "line_comments", "block_comments", "conditional_comments", "optimizer_hints",
    "tokens", "keyword_tokens", "operator_tokens", "delimiter_tokens",
    "quoted_identifiers", "single_quoted_literals", "double_quoted_literals",
})
COMMENT_MARKERS = frozenset({"COMMENT", "EXEC_COMMENT", "END_EXEC_COMMENT"})


def sql_input(sql):
    features = extract_features(sql)
    return {"sql_text": sql, "features": {key: features[key] for key in FEATURE_KEYS}}


def _structure(rows, exclude_format=False):
    keys = FEATURE_KEYS - FORMAT_FEATURES if exclude_format else FEATURE_KEYS
    values = []
    for row in rows:
        features = row["features"]
        if features.keys() != FEATURE_KEYS:
            raise ValueError("SQL feature keys differ from the release schema")
        # A missing AST count is different from the observed count zero.
        values.append({key: np.nan if features[key] is None else features[key] for key in keys})
    return values


def _masked_sql(rows, exclude_format=False):
    texts = [masked_text(row["sql_text"]) for row in rows]
    if exclude_format:
        # Ordinary comment bodies are already masked. Keep tokens describing executable content.
        return [" ".join(token for token in text.split() if token not in COMMENT_MARKERS) for text in texts]
    return texts


def make_preprocessor(view, *, exclude_format=False):
    """Create an unfitted encoder. Fit exclusively on the training partition."""
    if view not in VIEWS:
        raise ValueError(f"unknown SQL representation {view!r}")
    structure = Pipeline([
        ("rows", FunctionTransformer(_structure, kw_args={"exclude_format": exclude_format})),
        ("encode", DictVectorizer()),
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler(with_mean=False)),
    ])
    if view == "structure":
        return structure
    text = Pipeline([
        ("mask", FunctionTransformer(_masked_sql, kw_args={"exclude_format": exclude_format})),
        ("tfidf", TfidfVectorizer(
            tokenizer=str.split, token_pattern=None, lowercase=False, ngram_range=(1, 2),
        )),
    ])
    return FeatureUnion([("structure", structure), ("text", text)])


def make_classifier(model, params, *, seed=42, jobs=2):
    """Create an unfitted model with reproducible randomness and bounded RF workers."""
    if model == "logistic":
        return LogisticRegression(solver="lbfgs", max_iter=3000, random_state=seed, **params)
    if model == "linear_svc":
        return LinearSVC(dual="auto", max_iter=20000, random_state=seed, **params)
    if model == "random_forest":
        if jobs < 1:
            raise ValueError("forest workers must be a positive number")
        return RandomForestClassifier(n_estimators=200, n_jobs=jobs, random_state=seed, **params)
    raise ValueError(f"unknown SQL classifier {model!r}")


def fitted_pipeline(preprocessor, classifier):
    """Wrap the fitted components used for the final refit, including its vocabulary."""
    return Pipeline([("features", preprocessor), ("classifier", classifier)])


def predict_sql(pipeline, sql):
    return str(pipeline.predict([sql_input(sql)])[0])
