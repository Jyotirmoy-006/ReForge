"""
ReForge – Explicit live evaluation harness for Incident Intake.

Usage (from backend/):
    python scripts/eval_intake.py --file data/intake_dev.json

Makes one live LLM call per case (via parse_incident_message). Never invoked
automatically by tests or the UI.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from reforge import ensure_utf8_stdio
from reforge.intake import parse_incident_message
from reforge.loader import load_factory

DRAFT_FIELDS = ("is_machine_breakdown", "machine_id", "day", "start_time", "end_time")


def main() -> None:
    ensure_utf8_stdio()
    parser = argparse.ArgumentParser(description="Evaluate incident intake parser on labelled cases")
    parser.add_argument("--file", required=True, help="Path to labelled intake JSON file")
    parser.add_argument("--factory", default=None, help="Optional factory.json path")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent.parent
    factory_path = Path(args.factory) if args.factory else base_dir / "data" / "factory.json"
    cases_path = Path(args.file)
    if not cases_path.is_absolute() and not cases_path.exists():
        cases_path = base_dir / args.file

    factory = load_factory(factory_path)
    cases = json.loads(cases_path.read_text(encoding="utf-8"))

    exact_matches = 0
    wrong_non_null = 0
    failures: list[str] = []

    for idx, case in enumerate(cases, start=1):
        cid = case.get("id", f"CASE-{idx:02d}")
        msg = case["message"]
        day = int(case["current_day"])
        expected = case["expected"]

        res = parse_incident_message(message=msg, current_day=day, factory=factory)
        if not res.get("llm_available") or res.get("draft") is None:
            err = res.get("error", "LLM unavailable or failed")
            failures.append(f"{cid}: {err}")
            print(f"[{cid}] FAIL (LLM error) | expected={expected} | error={err}")
            continue

        actual = {k: res["draft"].get(k) for k in DRAFT_FIELDS}
        case_wrong = 0
        for k in DRAFT_FIELDS:
            if actual[k] is not None and actual[k] != expected.get(k):
                case_wrong += 1
        wrong_non_null += case_wrong

        passed = actual == expected
        if passed:
            exact_matches += 1
        else:
            failures.append(f"{cid}: expected={expected} actual={actual}")

        print(f"[{cid}] {'PASS' if passed else 'FAIL'} | expected={expected} | actual={actual}")

    total = len(cases)
    acc = (exact_matches / total * 100.0) if total else 0.0
    print("\n" + "=" * 72)
    print(f"Total cases       : {total}")
    print(f"Exact-draft match : {exact_matches}/{total} ({acc:.1f}%)")
    print(f"Wrong non-null    : {wrong_non_null}")
    print(f"Failures          : {len(failures)}")
    for f in failures:
        print(f"  - {f}")
    print("=" * 72)
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
