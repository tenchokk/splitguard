from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from . import __version__
from .checks import ERROR, INFO, WARNING, run_all

LABELS = {ERROR: "FAIL", WARNING: "WARN", INFO: " ok "}


def read_table(path: str) -> pd.DataFrame:
    suffix = Path(path).suffix.lower()
    if suffix in (".parquet", ".pq"):
        return pd.read_parquet(path)
    if suffix in (".tsv", ".tab"):
        return pd.read_csv(path, sep="\t")
    if suffix in (".jsonl", ".ndjson"):
        return pd.read_json(path, lines=True)
    return pd.read_csv(path)


def render(findings, train, test) -> str:
    lines = [f"train: {len(train):,} rows x {train.shape[1]} cols", f"test:  {len(test):,} rows x {test.shape[1]} cols", ""]
    order = {ERROR: 0, WARNING: 1, INFO: 2}
    for f in sorted(findings, key=lambda f: order[f.level]):
        lines.append(f"[{LABELS[f.level]}] {f.check}: {f.message}")
        examples = f.details.get("examples") or f.details.get("columns")
        if examples:
            lines.append(f"       e.g. {', '.join(map(str, examples[:5]))}")
    errors = sum(f.level == ERROR for f in findings)
    warnings = sum(f.level == WARNING for f in findings)
    lines += ["", f"{errors} error(s), {warnings} warning(s)"]
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="splitguard",
        description="Check a train/test split for leakage before you trust a validation score.",
    )
    p.add_argument("train", help="train file (csv, tsv, parquet, jsonl)")
    p.add_argument("test", help="test or validation file")
    p.add_argument("--target", help="target column in train")
    p.add_argument("--id", action="append", default=[], metavar="COL", help="row id column; repeatable")
    p.add_argument("--group", action="append", default=[], metavar="COL",
                   help="column that must not be shared across the split (user, patient, session); repeatable")
    p.add_argument("--max-rows", type=int, default=200_000, help="rows sampled for the statistical checks")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fail-on", choices=["error", "warning"], default="error",
                   help="lowest level that makes the exit code non-zero")
    p.add_argument("--json", action="store_true", help="print findings as JSON")
    p.add_argument("--version", action="version", version=f"splitguard {__version__}")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    try:
        train, test = read_table(args.train), read_table(args.test)
    except (OSError, ValueError) as e:
        print(f"splitguard: {e}", file=sys.stderr)
        return 2
    if train.empty or test.empty:
        print("splitguard: one of the files has no rows", file=sys.stderr)
        return 2

    findings = run_all(train, test, args.target, args.id, args.group, args.max_rows, args.seed)
    if args.json:
        print(json.dumps([f.to_dict() for f in findings], indent=2, default=str))
    else:
        print(render(findings, train, test))

    failing = {ERROR} if args.fail_on == "error" else {ERROR, WARNING}
    return 1 if any(f.level in failing for f in findings) else 0


if __name__ == "__main__":
    sys.exit(main())
