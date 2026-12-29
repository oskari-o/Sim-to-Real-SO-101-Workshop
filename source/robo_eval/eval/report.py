"""Aggregate results files into a success-rate table.

    python -m robo_eval.eval.report outputs/eval/*.jsonl            # markdown table
    python -m robo_eval.eval.report outputs/eval/*.jsonl --json     # machine-readable
"""
from __future__ import annotations

import argparse
import glob
import json

from .results import markdown_table, read_results, summarize


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", help="results .jsonl files (globs are expanded)")
    ap.add_argument("--json", action="store_true", help="print the summary as JSON")
    args = ap.parse_args(argv)
    paths, missing = set(), []
    for pattern in args.paths:
        found = glob.glob(pattern)
        paths.update(found) if found else missing.append(pattern)
    if missing:
        raise SystemExit(f"no results files match: {', '.join(missing)}")
    paths = sorted(paths)
    summary = summarize(read_results(paths))
    print(json.dumps(summary, indent=2) if args.json else markdown_table(summary))


if __name__ == "__main__":
    main()
