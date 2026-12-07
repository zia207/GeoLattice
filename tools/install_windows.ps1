<#
.SYNOPSIS
    Install GeoLattice on Windows 10 or 11 with pip (Python 3.11 to 3.14, 64-bit).

.DESCRIPTION
    PyPI has no Windows wheels for the GDAL Python bindings (the "gdal" package), so
    "pip install geolattice" skips GDAL on Windows. This script:

      1. creates a virtual environment with the Python version you choose,
      2. installs the GDAL wheel for that Python from Christoph Gohlke's
         geospatial-wheels (https://github.com/cgohlke/geospatial-wheels/releases),
      3. installs GeoLattice from PyPI (or from a local wheel, sdist or checkout),
      4. checks that "osgeo.gdal" and "geolattice" import.

    To use conda instead, see "Windows" in README.md.

.PARAMETER PythonVersion
    Python version to use through the "py" launcher, for example 3.11 or 3.14.

.PARAMETER PythonExe
    Path of the Python interpreter to create the environment with. When given, it is used in
    place of the "py" launcher and -PythonVersion is ignored (CI uses this).

.PARAMETER Venv
    Folder of the virtual environment to create (or reuse).

.PARAMETER Package
    What to install: "geolattice" (PyPI, the default), "geolattice[geostats]", a wheel or
    sdist path, or "." for the current checkout.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File tools\install_windows.ps1 -PythonVersion 3.11

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File tools\install_windows.ps1 -PythonVersion 3.14 -Venv C:\envs\geolattice314
#>
[CmdletBinding()]
param(
    [string]$PythonVersion = "3.11",
    [string]$PythonExe = "",
    [string]$Venv = ".venv-geolattice",
    [string]$Package = "geolattice"
)

# "Continue", not "Stop": Windows PowerShell 5.1 turns anything a native program writes to
# stderr (pip notices, Python warnings) into a terminating error under "Stop". Every native
# command is checked through its exit code instead.
$ErrorActionPreference = "Continue"

function Invoke-Checked {
    param([string]$Exe, [string[]]$Arguments)
    & $Exe @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Command failed ($LASTEXITCODE): $Exe $($Arguments -join ' ')" }
}

# 1. Virtual environment
$python = Join-Path $Venv "Scripts\python.exe"
if (-not (Test-Path $python)) {
    if ($PythonExe) {
        if (-not (Test-Path $PythonExe)) { throw "Python interpreter not found: $PythonExe" }
        Write-Host "Creating virtual environment $Venv with $PythonExe"
        Invoke-Checked $PythonExe @("-m", "venv", $Venv)
    } else {
        if (-not (Get-Command py -ErrorAction SilentlyContinue)) {
            throw "The Python launcher 'py' was not found. Install 64-bit Python $PythonVersion from python.org."
        }
        Write-Host "Creating virtual environment $Venv with Python $PythonVersion"
        Invoke-Checked py @("-$PythonVersion", "-m", "venv", $Venv)
    }
}
Invoke-Checked $python @("-m", "pip", "install", "--upgrade", "pip")

$tag = (& $python -c "import sys; print(f'cp{sys.version_info[0]}{sys.version_info[1]}')").Trim()
$bits = (& $python -c "import struct; print(struct.calcsize('P') * 8)").Trim()
if ($bits -ne "64") { throw "GeoLattice needs 64-bit Python; $python is $bits-bit." }

# 2. GDAL wheel for this Python version: the newest geospatial-wheels release that has one
# find_spec only looks for the module, so nothing is printed to stderr when GDAL is missing
$haveGdal = $false
& $python -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('osgeo') else 1)"
if ($LASTEXITCODE -eq 0) { $haveGdal = $true; Write-Host "GDAL bindings already installed" }

if (-not $haveGdal) {
    $pattern = "^gdal-[\d.]+-$tag-$tag-win_amd64\.whl$"
    Write-Host "Looking for a GDAL wheel matching $tag in cgohlke/geospatial-wheels"
    $headers = @{ "User-Agent" = "geolattice-install" }
    # A token (set in CI) lifts the GitHub API limit of 60 anonymous requests an hour
    if ($env:GITHUB_TOKEN) { $headers["Authorization"] = "Bearer $env:GITHUB_TOKEN" }
    $releases = Invoke-RestMethod -Uri "https://api.github.com/repos/cgohlke/geospatial-wheels/releases?per_page=30" `
        -Headers $headers -ErrorAction Stop
    $asset = $null
    foreach ($release in $releases) {
        $asset = $release.assets | Where-Object { $_.name -match $pattern } | Select-Object -First 1
        if ($asset) { break }
    }
    if (-not $asset) {
        throw "No GDAL wheel for $tag found in geospatial-wheels. Use conda instead: conda install -c conda-forge gdal"
    }
    Write-Host "Installing $($asset.name) from release $($release.tag_name)"
    Invoke-Checked $python @("-m", "pip", "install", $asset.browser_download_url)
}

# 3. GeoLattice
Write-Host "Installing $Package"
Invoke-Checked $python @("-m", "pip", "install", $Package)

# 4. Check
Invoke-Checked $python @("-c", "from osgeo import gdal; import geolattice; print('GDAL', gdal.__version__, '| GeoLattice', geolattice.__version__)")
Write-Host ""
Write-Host "Done. Activate the environment with:  $Venv\Scripts\Activate.ps1"
