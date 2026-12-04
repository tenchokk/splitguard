import numpy as np
import pandas as pd

from splitguard import run_all
from splitguard.checks import ERROR, check_key_overlap, separability, target_score
from splitguard.cli import main


def make_clean(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({
        "id": np.arange(n),
        "user": rng.integers(0, 10_000, n),
        "age": rng.normal(40, 10, n),
        "city": rng.choice(["pune", "delhi", "kochi"], n),
    })
    frame["label"] = (frame["age"] + rng.normal(0, 10, n) > 40).astype(int)
    return frame


def levels(findings, check):
    return [f.level for f in findings if f.check == check]


def test_clean_split_has_no_errors():
    data = make_clean()
    train, test = data.iloc[:1500], data.iloc[1500:].drop(columns="label")
    test = test[~test["user"].isin(train["user"])]
    findings = run_all(train, test, target="label", ids=["id"], groups=["user"])
    assert not [f for f in findings if f.level == ERROR]


def test_group_overlap_is_an_error():
    data = make_clean()
    data["user"] = data["user"] % 50
    findings = check_key_overlap(data.iloc[:1500], data.iloc[1500:], "user", "group")
    assert findings[0].level == ERROR
    assert findings[0].details["test_rows"] == 500


def test_duplicate_rows_are_found():
    data = make_clean()
    train = data.iloc[:1500]
    test = pd.concat([data.iloc[1500:], train.iloc[:100]]).drop(columns="label")
    findings = run_all(train, test, target="label", ids=["id"], groups=["user"])
    duplicate = [f for f in findings if f.check == "duplicate_rows"][0]
    assert duplicate.level == ERROR
    assert duplicate.details["test_rows"] == 100


def test_target_leak_column_is_flagged():
    data = make_clean()
    data["status_code"] = data["label"] * 7 + 1
    train, test = data.iloc[:1500], data.iloc[1500:].drop(columns="label")
    findings = run_all(train, test, target="label", ids=["id"], groups=["user"])
    leaks = [f for f in findings if f.check == "target_leak" and f.level == ERROR]
    assert [f.details["column"] for f in leaks] == ["status_code"]


def test_honest_feature_is_not_a_leak():
    data = make_clean()
    score, baseline = target_score(data["age"], data["label"])
    assert baseline < score < 0.95


def test_shifted_feature_is_flagged_as_drift():
    data = make_clean()
    train, test = data.iloc[:1500], data.iloc[1500:].copy()
    test["age"] += 60
    assert separability(train["age"], test["age"]) > 0.95
    assert separability(train["city"], test["city"]) < 0.6


def test_cli_exit_code(tmp_path):
    data = make_clean()
    data["user"] = data["user"] % 50
    data.iloc[:1500].to_csv(tmp_path / "train.csv", index=False)
    data.iloc[1500:].drop(columns="label").to_csv(tmp_path / "test.csv", index=False)
    base = [str(tmp_path / "train.csv"), str(tmp_path / "test.csv"), "--target", "label", "--id", "id"]
    assert main(base) == 0
    assert main(base + ["--group", "user"]) == 1
