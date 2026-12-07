"""Import every module of the installed geolattice package and record the result.

    python test_windows/import_all_modules.py [output_dir]

Writes module_imports.csv (module, status, seconds, error) and module_imports_summary.txt.
A module counts as OK if it imports. ImportError for an optional package that GeoLattice
does not install by default (GPU, cluster, Spark, large vision models) is "OPTIONAL".
"""

from __future__ import annotations

import csv
import importlib
import pkgutil
import platform
import sys
import time
import traceback
import warnings
from pathlib import Path

# Packages left out of a plain install on purpose (see requirements.txt header).
OPTIONAL = {
    "cupy", "cudf", "cuml", "cugraph", "cuspatial", "dask_cuda", "dask_jobqueue", "dask_kubernetes",
    "pyspark", "sedona", "h2o", "tensorflow", "segment_anything", "ultralytics", "open_clip",
    "terratorch", "transformers", "samgeo", "openeo", "pycausalml", "snaphu", "pdal", "numba",
}


def main() -> int:
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "results"
    out.mkdir(parents=True, exist_ok=True)
    warnings.simplefilter("ignore")

    import geolattice

    names = sorted(m.name for m in pkgutil.walk_packages(geolattice.__path__, "geolattice."))
    rows = []
    for name in names:
        t0 = time.perf_counter()
        try:
            importlib.import_module(name)
            status, err = "OK", ""
        except ImportError as exc:
            missing = (getattr(exc, "name", None) or "").split(".")[0]
            status = "OPTIONAL" if missing in OPTIONAL else "FAIL"
            err = f"{type(exc).__name__}: {exc}"
        except Exception as exc:  # noqa: BLE001
            status = "FAIL"
            err = f"{type(exc).__name__}: {exc} | " + traceback.format_exc().strip().splitlines()[-2].strip()
        rows.append((name, status, round(time.perf_counter() - t0, 3), err[:500]))

    with open(out / "module_imports.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["module", "status", "seconds", "error"])
        w.writerows(rows)

    counts = {s: sum(r[1] == s for r in rows) for s in ("OK", "OPTIONAL", "FAIL")}
    lines = [
        f"GeoLattice {geolattice.__version__} module import check",
        f"Python {platform.python_version()} on {platform.platform()}",
        f"Modules: {len(rows)}  OK: {counts['OK']}  OPTIONAL (missing opt-in package): {counts['OPTIONAL']}  "
        f"FAIL: {counts['FAIL']}",
        "",
    ] + [f"{s:8} {n}  {e}" for n, s, _, e in rows if s != "OK"]
    (out / "module_imports_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:3]))
    for n, s, _, e in rows:
        if s != "OK":
            print(f"  {s:8} {n}: {e[:160]}")
    return 1 if counts["FAIL"] else 0


if __name__ == "__main__":
    sys.exit(main())
