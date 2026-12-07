"""Run the GeoLattice test suite one file at a time and collect the results.

    python test_windows/run_tests.py [--timeout SECONDS] [--only PATTERN]

Run it from the repository root with the Python of the environment where GeoLattice is
installed (the tests import the installed package, not src/). Each test file runs in its
own pytest process, so a crash in one file cannot stop the others. Writes, under
test_windows/results/:

    junit/<file>.xml     JUnit XML per test file
    logs/<file>.log      pytest output per test file
    test_files.csv       one row per test file: counts, exit code, seconds
    test_cases.csv       one row per failed, errored or skipped test, with the message
"""

from __future__ import annotations

import argparse
import csv
import os
import platform
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "results"


def junit_counts(path: Path):
    """(tests, failures, errors, skipped, cases) from a JUnit XML file."""
    if not path.exists():
        return 0, 0, 0, 0, []
    root = ET.parse(path).getroot()
    suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
    tests = failures = errors = skipped = 0
    cases = []
    for s in suites:
        tests += int(s.get("tests", 0))
        failures += int(s.get("failures", 0))
        errors += int(s.get("errors", 0))
        skipped += int(s.get("skipped", 0))
        for case in s.iter("testcase"):
            for kind in ("failure", "error", "skipped"):
                el = case.find(kind)
                if el is not None:
                    msg = (el.get("message") or el.text or "").strip().replace("\n", " ")
                    cases.append((f"{case.get('classname')}::{case.get('name')}", kind, msg[:400]))
    return tests, failures, errors, skipped, cases


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--timeout", type=int, default=300, help="per-test timeout in seconds")
    ap.add_argument("--only", default="", help="run only test files whose path contains this text")
    args = ap.parse_args()

    (OUT / "junit").mkdir(parents=True, exist_ok=True)
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in (ROOT / "tests").rglob("test_*.py") if args.only in p.as_posix())
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", MPLBACKEND="Agg")

    rows, all_cases = [], []
    t_all = time.perf_counter()
    for i, f in enumerate(files, 1):
        rel = f.relative_to(ROOT).as_posix()
        stem = rel.replace("/", "__")[:-3]
        xml = OUT / "junit" / f"{stem}.xml"
        log = OUT / "logs" / f"{stem}.log"
        cmd = [sys.executable, "-m", "pytest", rel, "-q", "-rfEs", "-p", "no:cacheprovider",
               "-o", "addopts=", f"--timeout={args.timeout}", f"--junitxml={xml}"]
        t0 = time.perf_counter()
        with open(log, "w", encoding="utf-8", errors="replace") as fh:
            code = subprocess.call(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, env=env)
        secs = round(time.perf_counter() - t0, 1)
        tests, failures, errors, skipped, cases = junit_counts(xml)
        passed = tests - failures - errors - skipped
        rows.append((rel, tests, passed, failures, errors, skipped, code, secs))
        all_cases += [(rel, *c) for c in cases]
        print(f"[{i}/{len(files)}] {rel}: {passed} passed, {failures} failed, {errors} errors, "
              f"{skipped} skipped (exit {code}, {secs}s)", flush=True)

    with open(OUT / "test_files.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "tests", "passed", "failed", "errors", "skipped", "exit_code", "seconds"])
        w.writerows(rows)
    with open(OUT / "test_cases.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["file", "test", "outcome", "message"])
        w.writerows(all_cases)

    tot = [sum(r[k] for r in rows) for k in range(1, 6)]
    print(f"\nPython {platform.python_version()} on {platform.platform()}")
    print(f"{len(rows)} files, {tot[0]} tests: {tot[1]} passed, {tot[2]} failed, {tot[3]} errors, "
          f"{tot[4]} skipped in {round(time.perf_counter() - t_all)}s")
    return 1 if tot[2] or tot[3] else 0


if __name__ == "__main__":
    sys.exit(main())
