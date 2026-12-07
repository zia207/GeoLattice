# GeoLattice on Windows: module and test-suite results

Every GeoLattice module and the full test suite were run on Windows on 6 December 2026, in the environment that [`tools/install_windows.ps1`](../tools/install_windows.ps1) creates (see [`docs/INSTALL_WINDOWS.md`](../docs/INSTALL_WINDOWS.md)).

**Result: all 476 modules import, and the 1,997 tests give 1,782 passed, 0 failed, 0 errors and 215 skipped.** The first run found 6 failures: 4 were Windows bugs and 2 were out-of-date tests. They are fixed in 0.3.50 and the affected files were run again.

## Environment

| | |
|---|---|
| OS | Windows 10 Pro 22H2 (build 19045), 64-bit |
| Python | 3.11.0 (python.org), virtual environment `C:\Users\zia20\venvs\geolattice311` |
| GeoLattice | 0.3.50, wheel built from this repository with MSVC 2022 |
| GDAL | 3.11.4 (`gdal-3.11.4-cp311-cp311-win_amd64.whl`, cgohlke/geospatial-wheels) |
| Main packages | numpy 2.4.6, pandas 3.1.2, geopandas 1.2.1, shapely 2.2.0, pyproj 3.7.2, rasterio 1.4.4, pyogrio 0.13.0, PyTorch 2.15.0 (CPU), JAX 0.10.2 |
| GPU | NVIDIA Quadro M2000M (driver 538.18); not usable by GeoLattice's CUDA 13 extras |

The full package list is in [`results/environment_pip_freeze.txt`](results/environment_pip_freeze.txt) (335 packages).

## 1. Module imports

[`import_all_modules.py`](import_all_modules.py) imports each of the 476 modules of `geolattice`.

| Result | Modules |
|---|---|
| Import | 472 |
| Need an opt-in package that is not installed | 4: three need `h2o` (`geostatistics[...-h2o]`) and one needs `tensorflow` (`geostatistics-tensorflow`) |
| Fail | 0 |

Before the fix, `geolattice.geostatistics.ml.regression_kriging_tf` failed with `AttributeError: module 'os' has no attribute 'RTLD_NOLOAD'` (see Bugs fixed). Details: [`results/module_imports.csv`](results/module_imports.csv) and [`results/module_imports_summary.txt`](results/module_imports_summary.txt).

## 2. Test suite

[`run_tests.py`](run_tests.py) runs the 87 test files one at a time, each in its own pytest process with a 300-second per-test timeout. The first run took 24 minutes.

| | Tests | Passed | Failed | Errors | Skipped |
|---|---|---|---|---|---|
| First run | 1,993 | 1,772 | 6 | 0 | 215 |
| After fixes (5 files run again, 4 tests added) | 1,997 | 1,782 | 0 | 0 | 215 |

By area, after fixes:

| Area | Tests | Passed | Skipped |
|---|---|---|---|
| Remote sensing (`tests/rsense`, 39 files) | 845 | 809 | 36 |
| Geostatistics (incl. Bayesian, JAX and Poisson kriging) | 234 | 169 | 65 |
| Distributed computing (incl. its documentation examples) | 179 | 145 | 34 |
| Spatial causal inference (`tests/spatialcausal`) | 107 | 107 | 0 |
| Spatial statistics | 91 | 88 | 3 |
| Vector I/O, geoprocessing and analysis | 233 | 196 | 37 |
| Raster I/O, operations, terrain, hydrology, CRS | 28 | 28 | 0 |
| Spatial databases (`geolatticedb`) | 49 | 13 | 36 |
| Web and cloud GIS | 37 | 37 | 0 |
| Network and segregation analysis | 40 | 37 | 3 |
| Core, API, compute, utils, viz, WhiteboxTools, point clouds | 97 | 96 | 1 |
| Packaging (`requirements`, `install_options`) | 45 | 45 | 0 |
| Multidimensional rasters, imagery, I/O | 12 | 12 | 0 |
| **Total** | **1,997** | **1,782** | **215** |

Per file: [`results/test_files_final.csv`](results/test_files_final.csv). The first run is in [`results/test_files.csv`](results/test_files.csv), with every failed and skipped test and its message in [`results/test_cases.csv`](results/test_cases.csv). JUnit XML and pytest logs are in [`results/junit/`](results/junit), [`results/logs/`](results/logs) and, for the second run, [`results/rerun/`](results/rerun).

## 3. Bugs fixed

| Failure on Windows | Cause | Fix |
|---|---|---|
| `regression_kriging_tf` fails to import: `module 'os' has no attribute 'RTLD_NOLOAD'` | Linux-only CUDA cuBLAS preloading ran on every platform | Runs on Linux only (`src/geostatistics/ml/regression_kriging_tf.py`) |
| PMTiles and COPC files on disk fail to open: `Range reads for c:// are not built in` (3 tests in `test_open_cloud_native_vector_data.py`, 1 in `test_web.py`) | `urlparse("C:\\data\\x.pmtiles")` reads the drive letter as a URL scheme | Drive letters are local paths, and `file:///C:/...` URLs become Windows paths (`src/vector/open_cloud_native_vector_data.py`); 3 regression tests added |
| SpatiaLite cannot load `mod_spatialite.dll` from `SPATIALITE_LIBRARY_PATH` | Windows looks for the DLL's dependencies on `PATH`, not next to the DLL | The DLL's folder is added to `PATH`, `mod_spatialite.dll` is a candidate name, and the error message says how to get it on Windows (`src/spatial_bd/geolatticedb.py`). **Not tested**: no mod_spatialite on this machine |

Two tests were out of date on every platform, not only on Windows, and were updated:

- `tests/rsense/test_soil_moisture.py` expected `change_detection` and `load_soilgrids` to raise `NotImplementedError`, but both are implemented now. The test now checks the change-detection scaling (0 at the dry reference, 1 at the wet one) and the placeholder helper.
- `tests/spatialcausal/test_spatialcausal_core.py` expected the old PyCausalML install message. It now expects the current one, which gives the release-wheel URL because PyCausalML is not on PyPI.

## 4. Skipped tests (215)

| Tests | Reason | Windows-specific? |
|---|---|---|
| 98 | Need an NVIDIA GPU with CUDA 13 (CuPy, cuML, JAX GPU) | No. This machine's Quadro M2000M (Maxwell, driver 538) is not supported by CUDA 13 |
| 40 | Sample data (`Data/`) is not in the repository checkout (`Data/_shared/data_gdal`, tutorial data, UAV mosaic) | No |
| 24 | `mod_spatialite` is not installed (SpatiaLite and GeoPackage spatial SQL) | Yes: pip has no mod_spatialite for Windows. Use conda (`conda install -c conda-forge libspatialite`) or the gaia-gis.it download |
| 16 | Foundation-model weights are not downloaded | No |
| 12 | No PostGIS server configured | No |
| 3 | `snaphu` is not installed | Yes: no Windows build; `unwrap(method="native")` is used instead |
| 22 | Optional packages that a plain install does not include: `sedona` (7), `esda` (6), `statsmodels` (3), `dask_jobqueue` (2), `segregation` (2), `pdal` (1), `cartopy` (1) | No |

## Run it again

From the repository root, with the Python of the environment where GeoLattice is installed:

```powershell
& C:\Users\zia20\venvs\geolattice311\Scripts\Activate.ps1
python -m pip install pytest-timeout
python test_windows\import_all_modules.py
python test_windows\run_tests.py
```

On every release, the `test-windows` job of [`.github/workflows/publish.yml`](../.github/workflows/publish.yml) does a shorter version of this on Python 3.11 and 3.14: it installs the new Windows wheel with `install_windows.ps1`, runs `import_all_modules.py` and the 14 Windows-sensitive test files, and stops the PyPI upload if anything fails. Its results are kept as the `test-windows-py3.11` and `test-windows-py3.14` artifacts of the run.

`run_tests.py --only rsense` runs only the test files whose path contains `rsense`; `--timeout` sets the per-test limit in seconds. The tests import the installed package, so rebuild and reinstall the wheel after changing `src/`.

## Not covered

- **Python 3.14** was not tested; it is not installed on this machine.
- **GPU code paths** (98 tests), **SpatiaLite and GeoPackage SQL** (24), **PostGIS** (12) and tests that need the `Data/` folder or model weights did not run; see Skipped tests.
- The tutorial notebooks were not run.
