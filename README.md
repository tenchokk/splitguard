# splitguard

A small CLI tool that checks whether your train/test split has leakage **before** you train a model.

Validation score 0.92, leaderboard 0.71. This story happens about once in nearly every ML project, and most of the time the cause isn't the model but the split: the same customer on both sides, test rows copied into train, or a column that directly gives away the target. `splitguard` catches these in one command, so you find out in two seconds instead of after hours of training.

## What gets checked

| Check | What it looks for | Level |
|---|---|---|
| `id_overlap` | The same row id in both train and test | error |
| `group_overlap` | The same group (user, patient, session) on both sides | error |
| `duplicate_rows` | A test row that is an exact copy of a train row | error (above 1%), otherwise warning |
| `conflicting_labels` | Identical rows in train, but with different targets | warning |
| `target_leak` | A single column that predicts the target almost perfectly | error / warning |
| `drift` | A single column that separates train from test | error / warning |
| `columns` | A column present in only one file, or the target present in test | warning / error |

No model is trained for `target_leak` and `drift`. Each column is split into bins, a mapping is learned on half the rows, and the score is computed on the other half. So the result is on a hold-out, and high-cardinality columns (like raw ids) don't get flagged by mistake.

## Install

```bash
git clone https://github.com/tenchokk/splitguard.git
cd splitguard
pip install .
```

For Parquet files, use `pip install ".[parquet]"`. Requires Python 3.9+; the only dependencies are `pandas` and `numpy`.

## Usage

```bash
splitguard train.csv test.csv --target defaulted --id loan_id --group customer_id
```

- `--target` : the target column in train. If you don't pass it, `target_leak` and `conflicting_labels` are skipped.
- `--id` : the row id column. It isn't treated as a feature; only the overlap check runs on it.
- `--group` : a column that must not appear on both sides of the split. Repeat the flag for more than one.
- `--json` : machine-readable output, for CI or notebooks.
- `--fail-on warning` : non-zero exit code on warnings too.
- `--max-rows` : how many rows to sample for the statistical checks (default 200,000).

CSV, TSV, Parquet, and JSONL are supported.

## Example

The repo includes a script that builds a deliberately broken dataset:

```bash
python examples/make_demo.py
splitguard examples/train.csv examples/test.csv --target defaulted --id loan_id --group customer_id
```

```
train: 4,500 rows x 8 cols
test:  1,620 rows x 7 cols

[FAIL] id_overlap: 'loan_id': 120 value(s) appear in both files, covering 120 test row(s) (7.4%)
       e.g. 44, 62, 90, 98, 102
[FAIL] group_overlap: 'customer_id': 967 value(s) appear in both files, covering 1555 test row(s) (96.0%)
       e.g. 937, 1345, 867, 1163, 1250
[FAIL] duplicate_rows: 120 test row(s) (7.4%) are exact copies of a train row on all shared features
[FAIL] target_leak: 'recovery_calls' alone predicts the target almost perfectly (hold-out 1.000 vs baseline 0.575)
[FAIL] drift: 'application_year' alone separates train from test (AUC 0.955); a random split will not reflect test performance

5 error(s), 0 warning(s)
```

Here `recovery_calls` is information from *after* the default, which is why it gives away the target. `application_year` means the test set is data from the future, so a random K-fold score won't be trustworthy; you need a time-based split.

## Using it from Python

```python
import pandas as pd
from splitguard import run_all

findings = run_all(train_df, test_df, target="defaulted", ids=["loan_id"], groups=["customer_id"])
for f in findings:
    print(f.level, f.check, f.message)
```

## Exit codes

| Code | Meaning |
|---|---|
| 0 | No errors found |
| 1 | At least one error (or a warning, with `--fail-on warning`) |
| 2 | A file could not be read or is empty |

This makes it easy to drop into a CI pipeline right after the data-prep step.

## Limitations

To be honest, here's what this tool does **not** do:

- It only looks at single-column signals. If a leak is hidden in a combination of two columns, it will miss it.
- `duplicate_rows` works on exact matches. It doesn't catch near-duplicates (slightly different text, a resized image).
- A `drift` flag isn't always a bug. Sometimes the test set really does come from a different distribution; in that case it's just telling you to design your validation scheme accordingly.
- Data is loaded into memory, so for very large files it's better to sample first.

## Development

```bash
pip install -e ".[dev]"
pytest
```

Issues and pull requests are welcome. To add a new check, write a function in `src/splitguard/checks.py` that returns a list of `Finding`, and add it to `run_all`.

## License

MIT. See [LICENSE](LICENSE) for details.
