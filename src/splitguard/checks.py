from __future__ import annotations

from dataclasses import dataclass, field, asdict

import numpy as np
import pandas as pd

ERROR = "error"
WARNING = "warning"
INFO = "info"

NUMERIC_BINS = 32
MAX_CATEGORIES = 1000


@dataclass
class Finding:
    level: str
    check: str
    message: str
    details: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


def feature_columns(train, test, target=None, ids=(), groups=()):
    skip = set(ids) | set(groups) | ({target} if target else set())
    return [c for c in train.columns if c in test.columns and c not in skip]


def check_columns(train, test, target=None):
    findings = []
    only_train = [c for c in train.columns if c not in test.columns and c != target]
    only_test = [c for c in test.columns if c not in train.columns]
    if only_train:
        findings.append(Finding(
            WARNING, "columns",
            f"{len(only_train)} column(s) exist only in train, the model cannot use them at test time",
            {"columns": only_train},
        ))
    if only_test:
        findings.append(Finding(
            WARNING, "columns", f"{len(only_test)} column(s) exist only in test", {"columns": only_test},
        ))
    if target and target in test.columns:
        findings.append(Finding(ERROR, "columns", f"target column '{target}' is present in the test file"))
    return findings


def check_key_overlap(train, test, column, kind):
    """kind is 'id' or 'group'; both are the same check with a different meaning."""
    if column not in train.columns or column not in test.columns:
        missing = "train" if column not in train.columns else "test"
        return [Finding(WARNING, f"{kind}_overlap", f"column '{column}' not found in {missing}, check skipped")]
    train_keys = pd.Index(train[column].dropna().unique())
    test_keys = pd.Index(test[column].dropna().unique())
    shared = train_keys.intersection(test_keys)
    if len(shared) == 0:
        return [Finding(INFO, f"{kind}_overlap", f"'{column}': no value is shared between train and test")]
    rows = int(test[column].isin(shared).sum())
    return [Finding(
        ERROR, f"{kind}_overlap",
        f"'{column}': {len(shared)} value(s) appear in both files, covering {rows} test row(s) "
        f"({rows / len(test):.1%})",
        {"column": column, "shared_values": len(shared), "test_rows": rows,
         "examples": [str(v) for v in shared[:5]]},
    )]


def _row_hash(frame, columns):
    return pd.util.hash_pandas_object(frame[columns], index=False)


def check_duplicate_rows(train, test, features):
    if not features:
        return []
    train_hash = _row_hash(train, features)
    test_hash = _row_hash(test, features)
    mask = test_hash.isin(set(train_hash.unique()))
    count = int(mask.sum())
    if count == 0:
        return [Finding(INFO, "duplicate_rows", "no test row is an exact copy of a train row")]
    level = ERROR if count / len(test) >= 0.01 else WARNING
    return [Finding(
        level, "duplicate_rows",
        f"{count} test row(s) ({count / len(test):.1%}) are exact copies of a train row on all shared features",
        {"test_rows": count, "example_test_index": [int(i) for i in np.flatnonzero(mask.to_numpy())[:5]]},
    )]


def check_conflicting_labels(train, features, target):
    if not features or target not in train.columns:
        return []
    hashes = _row_hash(train, features)
    per_group = train[target].groupby(hashes.to_numpy()).nunique()
    conflicting = per_group[per_group > 1]
    if conflicting.empty:
        return []
    rows = int(hashes.isin(conflicting.index).sum())
    return [Finding(
        WARNING, "conflicting_labels",
        f"{len(conflicting)} group(s) of identical train rows carry different targets ({rows} rows); "
        "this caps the reachable score",
        {"groups": int(len(conflicting)), "rows": rows},
    )]


def _encode(values: pd.Series) -> np.ndarray:
    """Map a column to small integer codes; -1 is kept for missing values."""
    if pd.api.types.is_bool_dtype(values):
        values = values.astype("Int8")
    if pd.api.types.is_numeric_dtype(values):
        numeric = pd.to_numeric(values, errors="coerce").astype("float64")
        if numeric.nunique(dropna=True) <= NUMERIC_BINS:
            return pd.factorize(numeric)[0]
        binned = pd.qcut(numeric, NUMERIC_BINS, labels=False, duplicates="drop")
        return binned.fillna(-1).astype("int64").to_numpy()
    if pd.api.types.is_datetime64_any_dtype(values):
        return _encode(values.astype("int64").where(values.notna()))
    text = values.astype("string")
    top = text.value_counts().index[:MAX_CATEGORIES]
    text = text.where(text.isin(top) | text.isna(), "__other__")
    return pd.factorize(text)[0]


def _halves(n, seed=0):
    order = np.random.default_rng(seed).permutation(n)
    return order[: n // 2], order[n // 2:]


def _auc(scores, labels):
    ranks = pd.Series(scores).rank().to_numpy()
    positives = labels == 1
    n_pos, n_neg = int(positives.sum()), int((~positives).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    return float((ranks[positives].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def separability(train_col, test_col, seed=0):
    """AUC of telling a train row from a test row using this one column."""
    codes = _encode(pd.concat([train_col, test_col], ignore_index=True))
    labels = np.r_[np.zeros(len(train_col), dtype=int), np.ones(len(test_col), dtype=int)]
    fit, hold = _halves(len(codes), seed)
    prior = labels[fit].mean()
    stats = pd.DataFrame({"code": codes[fit], "label": labels[fit]}).groupby("code")["label"].agg(["sum", "count"])
    rate = (stats["sum"] + prior) / (stats["count"] + 1)
    scores = pd.Series(codes[hold]).map(rate).fillna(prior).to_numpy()
    return _auc(scores, labels[hold])


def check_drift(train, test, features, warn_at=0.80, error_at=0.95, max_rows=200_000, seed=0):
    findings = []
    train = train.sample(min(len(train), max_rows), random_state=seed)
    test = test.sample(min(len(test), max_rows), random_state=seed)
    scores = {c: separability(train[c], test[c], seed) for c in features}
    for column, auc in sorted(scores.items(), key=lambda kv: -kv[1]):
        if auc >= error_at:
            findings.append(Finding(
                ERROR, "drift",
                f"'{column}' alone separates train from test (AUC {auc:.3f}); "
                "a random split will not reflect test performance",
                {"column": column, "auc": round(auc, 4)},
            ))
        elif auc >= warn_at:
            findings.append(Finding(
                WARNING, "drift", f"'{column}' is distributed differently in test (AUC {auc:.3f})",
                {"column": column, "auc": round(auc, 4)},
            ))
    if not findings and features:
        worst = max(scores, key=scores.get)
        findings.append(Finding(
            INFO, "drift", f"no feature separates train from test (highest: '{worst}', AUC {scores[worst]:.3f})",
        ))
    return findings


def is_classification(target: pd.Series) -> bool:
    return not pd.api.types.is_numeric_dtype(target) or target.nunique() <= 20


def target_score(column: pd.Series, target: pd.Series, seed=0):
    """Hold-out score of predicting the target from this one column.

    Returns (score, baseline). Classification uses accuracy against the
    majority class, regression uses R^2 against the mean.
    """
    keep = target.notna().to_numpy()
    codes = _encode(column.reset_index(drop=True))[keep]
    y = target[keep].reset_index(drop=True)
    fit, hold = _halves(len(y), seed)
    frame = pd.DataFrame({"code": codes[fit], "y": y.iloc[fit].to_numpy()})
    if is_classification(y):
        majority = frame["y"].mode().iloc[0]
        mapping = frame.groupby("code")["y"].agg(lambda s: s.mode().iloc[0])
        predicted = pd.Series(codes[hold]).map(mapping).fillna(majority).to_numpy()
        truth = y.iloc[hold].to_numpy()
        return float((predicted == truth).mean()), float((truth == majority).mean())
    mean = frame["y"].mean()
    mapping = frame.groupby("code")["y"].mean()
    predicted = pd.Series(codes[hold]).map(mapping).fillna(mean).to_numpy()
    truth = y.iloc[hold].to_numpy().astype("float64")
    total = ((truth - truth.mean()) ** 2).sum()
    if total == 0:
        return 0.0, 0.0
    return float(1 - ((truth - predicted) ** 2).sum() / total), 0.0


def check_target_leak(train, features, target, max_rows=200_000, seed=0):
    if target not in train.columns:
        return [Finding(WARNING, "target_leak", f"target column '{target}' not found in train, check skipped")]
    train = train.sample(min(len(train), max_rows), random_state=seed)
    findings = []
    for column in features:
        score, baseline = target_score(train[column], train[target], seed)
        if baseline >= 1:
            continue
        lift = (score - baseline) / (1 - baseline)
        details = {"column": column, "score": round(score, 4), "baseline": round(baseline, 4)}
        if lift >= 0.98:
            findings.append(Finding(
                ERROR, "target_leak",
                f"'{column}' alone predicts the target almost perfectly "
                f"(hold-out {score:.3f} vs baseline {baseline:.3f})",
                details,
            ))
        elif lift >= 0.90:
            findings.append(Finding(
                WARNING, "target_leak",
                f"'{column}' is suspiciously predictive on its own (hold-out {score:.3f} vs baseline {baseline:.3f})",
                details,
            ))
    if not findings and features:
        findings.append(Finding(INFO, "target_leak", "no single feature gives the target away"))
    return findings


def run_all(train, test, target=None, ids=(), groups=(), max_rows=200_000, seed=0):
    features = feature_columns(train, test, target, ids, groups)
    findings = check_columns(train, test, target)
    for column in ids:
        findings += check_key_overlap(train, test, column, "id")
    for column in groups:
        findings += check_key_overlap(train, test, column, "group")
    findings += check_duplicate_rows(train, test, features)
    if target:
        findings += check_conflicting_labels(train, features, target)
        findings += check_target_leak(train, features, target, max_rows, seed)
    findings += check_drift(train, test, features, max_rows=max_rows, seed=seed)
    return findings
