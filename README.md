# PetaKit

Microscopy deconvolution with PetaKit5D algorithms (Richardson-Lucy, OTF-Masked Wiener).
GPU-first via CuPy, CPU fallback via NumPy/SciPy.

## Installation

```bash
git clone git@github.com:maragall/deconvolution.git
cd deconvolution

conda env create -f environment.yml
conda activate petakit
```

### Verify

```bash
petakit --check
```

This prints GPU status and dependency versions. The engine auto-detects CUDA GPUs and falls back to CPU if none are available.

## Windows Setup

### How to install the deconvolution program (Windows)

Pick one of the two ways to install.

**A — Prebuilt GUI (no Python needed):**

1. Download the latest Windows build:
   **[petakit-gui-windows-x64.zip](https://github.com/maragall/deconvolution/releases/download/win-preview-20260629/petakit-gui-windows-x64-20260629.zip)**
   (all builds: [Releases page](https://github.com/maragall/deconvolution/releases)).
2. **Right-click the `.zip` → Properties → tick *Unblock* → Apply.**
3. **Extract All…** to a short path like `C:\petakit-gui`. Extract the *whole* folder — `petakit-gui.exe` needs its sibling `_internal\` folder next to it.

That's the install — no further steps.

**B — From source (Python):**

Prereqs: **Python 3.11** (check *"Add Python to PATH"* during install) and **Git**.

```powershell
git clone https://github.com/maragall/deconvolution
cd deconvolution

python -m venv .venv
.\.venv\Scripts\Activate.ps1          # if blocked: Set-ExecutionPolicy -Scope Process -Bypass
python -m pip install --upgrade pip

# install the package without deps so GPU stays optional
pip install --no-deps .

# core engine deps
pip install "numpy>=2.0" tifffile scipy psfmodels psutil

# GUI deps
pip install pyqt5 "ndviewer-light @ git+https://github.com/Cephla-Lab/ndviewer_light.git"
pip install PyOpenGL pyconify zarr Pillow colorspacious viscm numba ml-dtypes

# GPU ONLY if the machine has an NVIDIA GPU + CUDA-12 driver
# (skip otherwise — CPU fallback is automatic)
pip install cupy-cuda12x
```

### How to run the deconvolution program (Windows)

**If you installed the prebuilt GUI (A):**

1. Open `C:\petakit-gui` and run **`petakit-gui.exe`** (run it from the extracted folder, not from inside the zip viewer — otherwise it opens in an archive app instead of running).
2. On the **"Windows protected your PC"** SmartScreen prompt → **More info → Run anyway** (the exe is unsigned, not unsafe).
3. Drag your acquisition folder (the one containing `ome_tiff\`) onto the drop zone, pick a channel, click **Run Deconvolution**.

The prebuilt GUI bundles CuPy — it uses an NVIDIA GPU with a CUDA-12 driver if present, otherwise falls back to CPU.

**If you installed from source (B):**

```powershell
.\.venv\Scripts\Activate.ps1                                       # activate the env first
python -c "from petakit import engine; print(engine.gpu_info())"   # verify: GPU name, or CPU fallback

petakit-gui                                                        # launch the GUI
petakit "C:\path\to\20x_FoxChase_488_555_640" --channel 561        # or headless CLI (add --no-gpu to force CPU)
```

Troubleshooting: `git` not found during install → install Git and reopen PowerShell (the viewer dep is fetched via git); PyQt window won't open → `pip install -U pyqt5` in a fresh shell; first CPU deconvolution is slow → demo a single channel/FOV.

## Usage

### GUI

```bash
petakit-gui
```

1. Browse to your acquisition folder
2. Select channel to process
3. Click "Run Deconvolution"

### Command Line

```bash
# OMW deconvolution (recommended, 2 iterations)
petakit /path/to/acquisition --channel 488

# RL deconvolution (max resolution, 15 iterations)
petakit /path/to/acquisition --channel 488 --method rl

# Force CPU (no GPU)
petakit /path/to/acquisition --channel 488 --no-gpu

# Verbose output
petakit /path/to/acquisition --channel 488 -v
```

### Python API

```python
from petakit import deconvolve, generate_psf, compute_psf_size, open_acquisition

# Open acquisition
acq = open_acquisition("/path/to/data")
meta = acq.metadata

# Compute PSF dimensions from optical parameters
nz_psf, nxy_psf = compute_psf_size(
    meta.nz, meta.dxy, meta.dz,
    wavelength=0.525, na=meta.na, ni=1.0
)

# Generate PSF
psf = generate_psf(
    nz=nz_psf, nxy=nxy_psf,
    dxy=meta.dxy, dz=meta.dz,
    wavelength=0.525, na=meta.na
)

# Deconvolve each FOV
for fov in acq.iter_fovs():
    stack = acq.get_stack(fov, channel="488")
    result = deconvolve(stack, psf)
```

## Supported Acquisition Formats

- **OME-TIFF**: `ome_tiff/*.ome.tiff`
- **Individual TIFF**: `*_Fluorescence_*_nm_Ex.tiff`

## Deconvolution Methods

| Method | Iterations | Use case |
|--------|-----------|----------|
| `omw` (default) | 2 | High throughput, fast convergence |
| `rl` | 15 | Maximum resolution, more iterations |

GPU is auto-detected via CuPy. Use `--no-gpu` to force CPU.

## Credits

- **PetaKit5D**: Ruan et al., Nature Methods 2024

## License

MIT
