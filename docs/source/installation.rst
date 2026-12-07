Installation
============

Requirements
------------

GeoLattice requires Python 3.10 or higher (tested on 3.11 and 3.14) on Linux, macOS and
Windows 10 or 11 (64-bit).

Core Dependencies
~~~~~~~~~~~~~~~~~

* NumPy >= 1.21.0
* SciPy >= 1.7.0
* Pandas >= 1.3.0
* Shapely >= 1.8.0
* GDAL >= 3.3.0 (on Windows, install it first; see below)
* PyProj >= 3.2.0

Basic Installation
------------------

Install from PyPI::

    pip install geolattice

Windows 10 and 11
~~~~~~~~~~~~~~~~~

PyPI has no Windows wheels for the GDAL Python bindings, so pip skips the ``gdal``
package on Windows. Install GDAL first, with conda::

    conda create -n geolattice -c conda-forge python=3.11 gdal   # or python=3.14
    conda activate geolattice
    python -m pip install geolattice

or with pip only, using the script in the repository, which installs the matching GDAL
wheel from https://github.com/cgohlke/geospatial-wheels and then GeoLattice::

    powershell -ExecutionPolicy Bypass -File tools\install_windows.ps1 -PythonVersion 3.11

The full step-by-step guide, with checks, Jupyter setup and troubleshooting, is
``docs/INSTALL_WINDOWS.md`` in the repository:
https://github.com/zia207/GeoLattice/blob/main/docs/INSTALL_WINDOWS.md

On Windows, ``snaphu`` is not installed (InSAR unwrapping uses ``method="native"``), and
on Python 3.14 neither are ``fiona`` and ``cloth-simulation-filter``; GeoLattice works
without them.

Install from source::

    git clone https://github.com/zia207/GeoLattice.git
    cd GeoLattice
    pip install -e .

Optional Dependencies
---------------------

I/O Support
~~~~~~~~~~~

For enhanced I/O capabilities::

    pip install geolattice[io]

This includes:
* Rasterio >= 1.2.0
* Fiona >= 1.8.0
* GeoPandas >= 0.10.0

GPU/Compute Support
~~~~~~~~~~~~~~~~~~~

For GPU acceleration and parallel computing::

    pip install geolattice[compute]

This includes:
* CuPy >= 10.0.0
* Numba >= 0.56.0
* Dask >= 2021.10.0

Visualization
~~~~~~~~~~~~~

For visualization capabilities::

    pip install geolattice[viz]

This includes:
* Matplotlib >= 3.5.0
* Plotly >= 5.0.0
* Folium >= 0.12.0
* PyVista >= 0.35.0

WhiteboxTools Integration
~~~~~~~~~~~~~~~~~~~~~~~~~~

For WhiteboxTools integration::

    pip install geolattice[whitebox]

This includes:
* Whitebox >= 2.0.0

All Optional Dependencies
~~~~~~~~~~~~~~~~~~~~~~~~~~

To install all optional dependencies::

    pip install geolattice[all]

Development Installation
------------------------

For development::

    git clone https://github.com/zia207/GeoLattice.git
    cd GeoLattice
    pip install -e .[dev]

This will install the package in development mode along with development tools:
* pytest >= 7.0.0
* pytest-cov >= 3.0.0
* black >= 22.0.0
* flake8 >= 4.0.0
* mypy >= 0.950
* sphinx >= 4.5.0
* sphinx-rtd-theme >= 1.0.0

Verifying Installation
----------------------

To verify your installation::

    python -c "import geolattice; from osgeo import gdal; print(geolattice.__version__, gdal.__version__)"

You should see the version number printed.
