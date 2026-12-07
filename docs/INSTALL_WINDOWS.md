# Installing GeoLattice on Windows 10 and 11

This guide installs GeoLattice on 64-bit Windows 10 or 11 with Python 3.11 or 3.14. GeoLattice and almost all of its dependencies come from PyPI as ready-built Windows wheels. The one exception is **GDAL**: PyPI has no Windows wheels for the GDAL Python bindings (`osgeo`), so you install GDAL first, from conda-forge or from Christoph Gohlke's [geospatial-wheels](https://github.com/cgohlke/geospatial-wheels/releases), and then install GeoLattice.

## Contents

- [What you need](#what-you-need)
- [Why `pip install geolattice` fails on its own](#why-pip-install-geolattice-fails-on-its-own)
- [Option 1: conda (recommended)](#option-1-conda-recommended)
- [Option 2: pip with the install script](#option-2-pip-with-the-install-script)
- [Option 3: pip by hand](#option-3-pip-by-hand)
- [Until the fixed release is on PyPI](#until-the-fixed-release-is-on-pypi)
- [Check the installation](#check-the-installation)
- [Use the environment in Jupyter and VS Code](#use-the-environment-in-jupyter-and-vs-code)
- [What is different on Windows](#what-is-different-on-windows)
- [Troubleshooting](#troubleshooting)
- [Uninstall](#uninstall)

## What you need

- Windows 10 or 11, 64-bit.
- 64-bit Python 3.11 or 3.14 from [python.org](https://www.python.org/downloads/windows/) (tick "Add python.exe to PATH" and keep the `py` launcher), or [Miniforge](https://conda-forge.org/download/) for conda. Python 3.10, 3.12 and 3.13 also work; this guide was tested on 3.11 and 3.14.
- About 6 GB of free disk space. A full install is around 330 packages, including PyTorch, JAX and VTK.
- An internet connection. No C compiler is needed when you install from wheels.

Install GeoLattice into its **own environment** (a conda environment or a virtual environment), not into your main Python. A full install upgrades packages such as NumPy and pandas, which can break other projects that share the same Python.

## Why `pip install geolattice` fails on its own

GeoLattice 0.3.49 and older list `gdal` and `snaphu` as dependencies on every platform. Neither has a Windows wheel, so pip downloads their source code and tries to compile it, which fails:

```text
extensions/gdal_wrap.cpp: fatal error C1083: Cannot open include file: 'cpl_port.h': No such file or directory
ERROR: Failed building wheel for gdal
CMake Error at CMakeLists.txt:15 (message): Windows is not supported as a target platform.
ERROR: Failed building wheel for snaphu
```

From version 0.3.50, pip skips `gdal` and `snaphu` on Windows (and `fiona` and `cloth-simulation-filter` on Windows with Python 3.14). You still install GDAL yourself, as in the options below, because many GeoLattice functions call GDAL directly.

## Option 1: conda (recommended)

conda-forge builds GDAL for Windows for every Python version, so this is the simplest route.

1. Install [Miniforge](https://conda-forge.org/download/) and open the **Miniforge Prompt** (or run `conda init powershell` once and reopen PowerShell).
2. Create an environment with Python and GDAL:

   ```powershell
   conda create -n geolattice311 -c conda-forge python=3.11 gdal
   ```

   For Python 3.14 use `python=3.14` (and a name such as `geolattice314`).
3. Activate it and install GeoLattice:

   ```powershell
   conda activate geolattice311
   python -m pip install --upgrade pip
   python -m pip install geolattice
   ```

4. [Check the installation](#check-the-installation).

## Option 2: pip with the install script

[`tools/install_windows.ps1`](../tools/install_windows.ps1) does every pip step for you: it creates a virtual environment, installs the GDAL wheel that matches your Python from geospatial-wheels, installs GeoLattice and checks that `osgeo.gdal` and `geolattice` import.

1. Download the script, or clone the repository and open PowerShell in the folder that contains `tools\`. To download it on its own:

   ```powershell
   New-Item -ItemType Directory -Force tools | Out-Null
   Invoke-WebRequest https://raw.githubusercontent.com/zia207/GeoLattice/main/tools/install_windows.ps1 -OutFile tools\install_windows.ps1
   ```

2. Run it for the Python version you want:

   ```powershell
   powershell -ExecutionPolicy Bypass -File tools\install_windows.ps1 -PythonVersion 3.11 -Venv $HOME\venvs\geolattice311
   ```

   ```powershell
   powershell -ExecutionPolicy Bypass -File tools\install_windows.ps1 -PythonVersion 3.14 -Venv $HOME\venvs\geolattice314
   ```

   `-ExecutionPolicy Bypass` applies to this one command only; it does not change your system's PowerShell policy.
3. The last lines print the GDAL and GeoLattice versions, for example `GDAL 3.11.4 | GeoLattice 0.3.50`.
4. Activate the environment whenever you use GeoLattice:

   ```powershell
   & $HOME\venvs\geolattice311\Scripts\Activate.ps1
   ```

Script parameters:

| Parameter | Default | Meaning |
|---|---|---|
| `-PythonVersion` | `3.11` | Python version, picked with the `py` launcher (`py -3.11`) |
| `-PythonExe` | none | Path of a `python.exe` to create the environment with, in place of the `py` launcher; `-PythonVersion` is then ignored |
| `-Venv` | `.venv-geolattice` | Folder of the virtual environment; created if missing, reused if present |
| `-Package` | `geolattice` | What to install: `geolattice` from PyPI, an extra such as `"geolattice[geostats]"`, a wheel file, or `.` for a source checkout |

## Option 3: pip by hand

These are the same steps the script runs, for Python 3.11. For Python 3.14 replace `3.11` with `3.14` and `cp311` with `cp314`.

1. Create and activate a virtual environment:

   ```powershell
   py -3.11 -m venv $HOME\venvs\geolattice311
   & $HOME\venvs\geolattice311\Scripts\Activate.ps1
   python -m pip install --upgrade pip
   ```

   If PowerShell refuses to run `Activate.ps1`, see [PowerShell does not run scripts](#powershell-does-not-run-scripts).
2. Install the GDAL wheel for your Python from [geospatial-wheels](https://github.com/cgohlke/geospatial-wheels/releases). Open the newest release that has a file named `gdal-<version>-cp311-cp311-win_amd64.whl` and install it by its link. When this guide was written these were:

   | Python | Release | File |
   |---|---|---|
   | 3.11 | v2025.10.25 | `gdal-3.11.4-cp311-cp311-win_amd64.whl` |
   | 3.14 | v2026.11.14 | `gdal-3.13.3-cp314-cp314-win_amd64.whl` |

   ```powershell
   python -m pip install https://github.com/cgohlke/geospatial-wheels/releases/download/v2025.10.25/gdal-3.11.4-cp311-cp311-win_amd64.whl
   ```

3. Install GeoLattice:

   ```powershell
   python -m pip install geolattice
   ```

4. [Check the installation](#check-the-installation).

## Until the fixed release is on PyPI

Until GeoLattice 0.3.50 is published, `pip install geolattice` still gets 0.3.49 and fails on `gdal` and `snaphu`. Install 0.3.50 from the repository instead. Follow Option 2 or 3 to create the environment and install GDAL, then install from a wheel built from the repository:

```powershell
git clone https://github.com/zia207/GeoLattice.git
cd GeoLattice
python -m pip wheel --no-deps . -w dist          # needs the Microsoft C++ Build Tools
python -m pip install dist\geolattice-0.3.50-cp311-cp311-win_amd64.whl
```

With the script, pass the wheel file: `tools\install_windows.ps1 -PythonVersion 3.11 -Package dist\geolattice-0.3.50-cp311-cp311-win_amd64.whl`.

## Check the installation

With the environment activated:

```powershell
python -c "import geolattice; from osgeo import gdal; print('GeoLattice', geolattice.__version__, '| GDAL', gdal.__version__)"
```

A short end-to-end check that writes a raster with GDAL, reads it back with GeoLattice, and reads and writes a vector file:

```powershell
python -c "import tempfile, os, numpy as np, geopandas as gpd; from shapely.geometry import Point; from osgeo import gdal, osr; import geolattice; d = tempfile.mkdtemp(); p = os.path.join(d, 'r.tif'); ds = gdal.GetDriverByName('GTiff').Create(p, 10, 10, 1, gdal.GDT_Float32); ds.SetGeoTransform([0, 1, 0, 10, 0, -1]); s = osr.SpatialReference(); s.ImportFromEPSG(4326); ds.SetProjection(s.ExportToWkt()); ds.GetRasterBand(1).WriteArray(np.arange(100, dtype='float32').reshape(10, 10)); ds = None; g = gpd.GeoDataFrame({'v': [1, 2]}, geometry=[Point(1, 1), Point(2, 2)], crs=4326); g.to_file(os.path.join(d, 'p.gpkg')); print(gpd.read_file(os.path.join(d, 'p.gpkg')).shape, gdal.Open(p).ReadAsArray().sum())"
```

It prints `(2, 2) 4950.0`.

## Use the environment in Jupyter and VS Code

The tutorial notebooks need the environment registered as a Jupyter kernel:

```powershell
python -m pip install ipykernel
python -m ipykernel install --user --name geolattice311 --display-name "Python 3.11 (GeoLattice)"
```

Then pick **Python 3.11 (GeoLattice)** as the kernel in JupyterLab, or with **Select Kernel** in VS Code. In VS Code you can also choose `C:\Users\<you>\venvs\geolattice311\Scripts\python.exe` with **Python: Select Interpreter**.

## What is different on Windows

| Package | Windows | GeoLattice falls back to |
|---|---|---|
| `gdal` | Not installed by pip; install it first (conda-forge or geospatial-wheels) | Nothing: raster I/O, CRS, warping and vector reading call GDAL directly |
| `snaphu` | Not installed (no Windows build) | `rsense.insar.unwrap(method="native")` |
| `fiona` | Not installed on Python 3.14 (no wheel) | pyogrio, which GeoPandas uses by default |
| `cloth-simulation-filter` | Not installed on Python 3.14 (no wheel) | The built-in cloth simulation filter in `rsense.lidar` |

### SpatiaLite and GeoPackage SQL

The SpatiaLite and GeoPackage backends of `geolattice.geolatticedb` load the `mod_spatialite` SQLite extension, which pip does not install. With conda: `conda install -c conda-forge libspatialite`. Without conda: download `mod_spatialite` for Windows (amd64) from [gaia-gis.it](https://www.gaia-gis.it/gaia-sins/), unpack it, and point GeoLattice at the DLL:

```powershell
$env:SPATIALITE_LIBRARY_PATH = "C:	ools\mod_spatialite\mod_spatialite.dll"
```

GeoLattice adds that folder to `PATH` so Windows finds the DLLs that `mod_spatialite.dll` depends on.

### GPU

GPU extras (`compute`, `geostatistics-gpu`, `rsense-gpu`) need an NVIDIA GPU and CUDA 13; Spark (`distributed-spark`) needs Java 17 or newer.

Test results on Windows (all 476 modules and the full test suite) are in [`test_windows/README.md`](../test_windows/README.md).

## Troubleshooting

### `Cannot open include file: 'gdal.h'` or `Failed building wheel for gdal`

pip is compiling GDAL from source because no GDAL is installed in the environment, or because you are installing GeoLattice 0.3.49. Install the GDAL wheel or conda package first (Options 1 to 3), and install GeoLattice 0.3.50 or newer ([until the fixed release is on PyPI](#until-the-fixed-release-is-on-pypi)).

### `Windows is not supported as a target platform` (snaphu)

You are installing GeoLattice 0.3.49 or older, which requires `snaphu` on Windows. Install 0.3.50 or newer.

### `GDAL Python bindings are required ...`

GeoLattice is installed but `osgeo` is not. Install GDAL into the same environment: `conda install -c conda-forge gdal`, or the geospatial-wheels file from Option 3, step 2.

### `ImportError: DLL load failed while importing _gdal`

Usually a GDAL from another installation (OSGeo4W, QGIS, a conda base environment) is found first. Run GeoLattice from a fresh, activated environment, and remove GDAL folders from `PATH` and the `GDAL_DATA` / `PROJ_LIB` / `PROJ_DATA` variables in that terminal. Don't mix a geospatial-wheels GDAL into a conda environment, or a conda GDAL into a venv.

### PowerShell does not run scripts

The error reads `Activate.ps1 cannot be loaded because running scripts is disabled on this system`. Allow local scripts for your user account once:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Or skip activation and call the environment's Python directly, for example `$HOME\venvs\geolattice311\Scripts\python.exe`.

### Errors about very long file paths during install

Some packages (PyTorch, VTK) have deep folders. Keep the environment in a short path such as `C:\Users\<you>\venvs\geolattice311`, or turn on Windows long paths (Settings > System > For developers > Enable long paths, or ask an administrator).

### pip takes a long time on "looking at multiple versions"

Upgrade pip first (`python -m pip install --upgrade pip`). Old pip versions (22.x) backtrack much more slowly on GeoLattice's large dependency set.

## Uninstall

Delete the environment; nothing is installed outside it:

```powershell
Remove-Item -Recurse -Force $HOME\venvs\geolattice311     # pip environment
conda env remove -n geolattice311                         # conda environment
jupyter kernelspec uninstall geolattice311                # Jupyter kernel, if you registered one
```
