"""Guard against label-based slicing with a negative bound.

`df.loc[-n:]` on the default RangeIndex is a *label* lookup, not a positional one.
Label -n does not exist, so pandas starts from the first row and silently returns the
whole frame instead of the last n rows. The positional form is `df.iloc[-n:]`.

This is a source scan rather than a behavioural test because the example scripts import
akshare and tkinter at module scope, so they cannot be imported in CI.
"""
import re
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

# `.loc[-` followed by a name or number and a colon, e.g. .loc[-lookback:] or .loc[-5:]
PATTERN = re.compile(r"\.loc\[\s*-\s*\w+\s*:")


def test_pandas_still_behaves_this_way():
    """Pin the behaviour the guard exists for, so the rule is self-documenting."""
    df = pd.DataFrame({"close": range(1000)})
    assert len(df.loc[-400:]) == 1000      # label slice: everything
    assert len(df.iloc[-400:]) == 400      # positional slice: the last 400


def test_no_negative_label_slices_in_repo():
    offenders = []
    for path in sorted(REPO_ROOT.rglob("*.py")):
        if ".git" in path.parts or path.name == Path(__file__).name:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for lineno, line in enumerate(text.splitlines(), start=1):
            if PATTERN.search(line):
                rel = path.relative_to(REPO_ROOT).as_posix()
                offenders.append(f"{rel}:{lineno}: {line.strip()}")

    assert not offenders, (
        "Negative bound passed to .loc, which slices by label and returns the whole "
        "frame. Use .iloc for positional slicing:\n  " + "\n  ".join(offenders)
    )
