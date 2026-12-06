"""Print the quality report for a CSV, and optionally what changed against a cleaned CSV.

No LLM, no API key. Usage:
    poetry run python scripts/show_quality_report.py data/messy_data.csv
    poetry run python scripts/show_quality_report.py data/messy_data.csv --after cleaned.csv
    poetry run python scripts/show_quality_report.py data/messy_data.csv --json
"""

import argparse
import json

import pandas as pd

from data_cleaning_agent.quality_report import (
    build_quality_report,
    compare_reports,
    format_report_for_prompt,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("csv", help="CSV to profile")
    parser.add_argument("--after", help="cleaned CSV to compare against")
    parser.add_argument("--json", action="store_true", help="print the full report as JSON")
    args = parser.parse_args()

    before = build_quality_report(pd.read_csv(args.csv))
    if args.json:
        print(json.dumps(before, indent=2))
        return

    print(f"=== Issues in {args.csv}")
    for issue in before["issues"]:
        print(f"[{issue['severity']:<6}] {issue['column'] or '(rows)'}: {issue['message']}")

    print("\n=== What the LLM sees")
    print(format_report_for_prompt(before))

    if args.after:
        after = build_quality_report(pd.read_csv(args.after))
        print(f"\n=== What changed in {args.after}")
        for change in compare_reports(before, after):
            print(f"- {change['column'] or '(rows)'}: {change['message']}")
        remaining = [i for i in after["issues"] if i["severity"] != "low"]
        print(f"\n=== Issues left after cleaning ({len(remaining)} high/medium)")
        for issue in remaining:
            print(f"[{issue['severity']:<6}] {issue['column'] or '(rows)'}: {issue['message']}")


if __name__ == "__main__":
    main()
