# Environment Setup & Recreation Guide (`good-game`)

All Python development, data ingestion, backtesting, and GPU training for `good-game` MUST run **exclusively inside the isolated Conda environment named `good-game`** (never in Conda `base` or global Python).

---

## 1. Current Phase 1 Environment Snapshot
* **Conda Environment Name:** `good-game`
* **Python Version:** `3.12.16`
* **Location on this workstation:** `C:\Users\Saulius\anaconda3\envs\good-game`
* **Hardware Profile:** NVIDIA GeForce RTX 5090 (Blackwell `sm_120`, 32 GB GDDR7 VRAM, Driver `610.88`, CUDA UMD `13.3`), Intel Core i9-12900K (16C / 24T), 128 GB RAM, Windows 11 Pro.
* **Lock / Spec Files in Repository Root:**
  - `environment.yml` — full Conda + pip environment specification exported from `good-game`.
  - `requirements.txt` — exact `pip freeze` output from inside `good-game`.

> **PowerShell Tip on Windows (`pwsh`):** If the default `conda` PowerShell alias (`Invoke-Conda`) throws argument errors or buffers stdout during long training runs, invoke `conda.exe` directly with `--no-capture-output`:
> ```powershell
> $conda = "C:\Users\Saulius\anaconda3\Scripts\conda.exe"
> & $conda run --no-capture-output -n good-game python research/verify_data_and_env.py
> ```

---

## 2. Recreating the `good-game` Environment from Scratch (Windows)

### Option A — One-Command Conda Recreation (Recommended)
```powershell
conda env create -f environment.yml
conda activate good-game
```

### Option B — Clean Manual Recreation via `requirements.txt`
```powershell
conda create -n good-game python=3.12 pip -y
conda run -n good-game python -m pip install --upgrade pip
conda run -n good-game python -m pip install -r requirements.txt
```

---

## 3. Phase 2 GPU / CUDA PyTorch & ML Upgrade (RTX 5090 Blackwell `sm_120`)

Phase 1 intentionally keeps `good-game` lightweight (verification + data tooling only). When launching Phase 2, install PyTorch and the quantitative ML stack **strictly inside `good-game`**:

> **CRITICAL RTX 5090 (`sm_120`) & PANDAS 3.1 RULES:**
> 1. Do **NOT** run a bare `pip install torch` (PyPI defaults install CPU-only wheels; older `cu121`/`cu124`/`cu126` wheels lack Blackwell `sm_120` kernels). Prefer **`cu130` (`torch 2.14.1+cu130`, matched to Driver `610.88` / CUDA `13.3`)** or `cu132` (`2.15.0+cu132`), always pass `--extra-index-url https://download.pytorch.org/whl/cu130` on subsequent `pip install` calls so Cycle 5 libraries never overwrite CUDA PyTorch with CPU wheels, and avoid `xformers` on Windows Blackwell (use native PyTorch SDPA).
> 2. `good-game` runs **`pandas==3.1.2` and `numpy==2.5.5`**: enforce Copy-on-Write (`.loc`), use `'ME'`/`'QE'`/`'YE'` resample aliases (not removed `'M'`/`'Q'`/`'Y'`), `.day_of_week` (not `.dayofweek`), and normalize `DatetimeIndex` units (`tz_localize(None).as_unit("ns")`) before joining across `yfinance` / `Parquet` / `Polars`.

```powershell
$conda = "C:\Users\Saulius\anaconda3\Scripts\conda.exe"

# 1. Install Blackwell-compatible PyTorch (CUDA 13.0 recommended for CUDA 13.3 driver + modern HF stack)
& $conda run --no-capture-output -n good-game python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu130

# 2. Install Phase 2 quant, GPU GBDT, stats, optimization & testing libraries (keep --extra-index-url cu130!)
& $conda run --no-capture-output -n good-game python -m pip install --extra-index-url https://download.pytorch.org/whl/cu130 `
    polars scipy statsmodels scikit-learn numba `
    lightgbm xgboost catboost optuna `
    matplotlib seaborn tqdm pydantic pyyaml pytest

# 3. Optional Tier 4 NLP / Time-Series Foundation Model libraries (Cycle 5; keep --extra-index-url cu130!)
& $conda run --no-capture-output -n good-game python -m pip install --extra-index-url https://download.pytorch.org/whl/cu130 `
    transformers accelerate safetensors chronos-forecasting

# 4. Verify RTX 5090 sm_120 CUDA execution
& $conda run --no-capture-output -n good-game python -c "import torch; assert torch.cuda.is_available() and '+cu' in torch.__version__; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), torch.cuda.get_device_capability(0)); a=torch.randn(1024,1024,device='cuda'); print('sm_120 OK:', round((a@a).sum().item(), 2))"

# 5. Re-export updated lock files after installing Phase 2 dependencies
& $conda run --no-capture-output -n good-game python -m pip freeze | Set-Content -Path requirements.txt -Encoding UTF8
& $conda env export -n good-game --no-builds | Set-Content -Path environment.yml -Encoding UTF8
```
