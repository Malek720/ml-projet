# Local setup: Windows with an NVIDIA GPU

For the desktop PC (i5-12400F, 32 GB RAM, RTX 3060) and the `_DESKTOP` notebooks, including the fusion.

The GPU is only needed for the skin images (part B). If you only want the 15 models, do steps 2 to 4, run the command below, and go to step 7:

```powershell
pip install numpy pandas matplotlib seaborn scipy scikit-learn xgboost lightgbm catboost kagglehub ipykernel
```

For the Fedora laptop, see [Linux laptop](#linux-laptop-no-nvidia-gpu) at the end. To run on Kaggle instead, see [SETUP_KAGGLE.md](SETUP_KAGGLE.md).

Commands are for **PowerShell**. You need about 30 GB of free disk space.

## 1. Check the NVIDIA driver

```powershell
nvidia-smi
```

Look at **CUDA Version** at the top right:

- **13.0 or higher:** continue.
- **Lower, or the command is not found:** install the latest driver from [nvidia.com/drivers](https://www.nvidia.com/drivers), then restart the PC.

You do not need to install the CUDA Toolkit: PyTorch brings its own copy.

## 2. Install Git, Python 3.12 and VS Code

```powershell
winget install Git.Git
winget install Python.Python.3.12
winget install Microsoft.VisualStudioCode
```

Close and reopen PowerShell, then check:

```powershell
git --version
py -3.12 --version
```

In VS Code, install the **Python** and **Jupyter** extensions.

## 3. Get the project and the data

### 3.1 Clone the repository

```powershell
cd C:\
git clone https://github.com/Malek720/ml-projet.git
cd C:\ml-projet
```

Keep a short path without accents or spaces. Avoid OneDrive folders, because syncing can lock files during training.

Git contains the code, the guides and the empty folders. **The datasets and the trained detectors are not in it.**

### 3.2 Add the data

Copy it from the laptop, or download it again. The links are in the "Data" section of `README.md`.

```
C:\ml-projet\
├── data\raw\
│   ├── HAM10000_metadata.csv
│   ├── dermatology.data
│   ├── diabete\                                    <- optional: downloaded if missing
│   ├── rein\                                       <- optional: downloaded if missing
│   ├── HAM10000_images_part_1\                     <- part B only
│   ├── HAM10000_images_part_2\                     <- part B only
│   └── HAM10000_segmentations_lesion_tschandl\     <- part B only: masks
└── models\runs_complet\                           <- part B only: trained detectors, if you have them
```

- **Images:** Windows treats `HAM10000_images_part_1` and `ham10000_images_part_1` as the same folder. Copy only the uppercase ones.
- **Masks:** the easiest source is Kaggle. `SETUP_KAGGLE.md` explains how to download only the masks. They are also on [Harvard Dataverse](https://doi.org/10.7910/DVN/DBW86T).
- **Trained detectors:** copy the whole `runs_complet` folder, including the `fini.txt` and `essai_*.csv` files. Without it, part B trains all 4 detectors.
- **To save time:** also copy the three `cache_...` folders from the laptop's `data\processed\`. The 15 models will not be trained again.

## 4. Create the environment

```powershell
cd C:\ml-projet
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
```

If PowerShell says that running scripts is disabled, run this once and activate again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

The prompt should now start with `(.venv)`.

## 5. Install PyTorch for the GPU

Do this **before** the other libraries. On Windows, a plain `pip install torch` gives the CPU version.

```powershell
python -m pip install --upgrade pip
pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu130
```

This is the version used on Kaggle. If you cannot update the driver, replace `cu130` with `cu126`.

Then the rest:

```powershell
pip install -r requirements-peau.txt
```

## 6. Check the GPU

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

Expected: a version ending in `+cu130`, then `True`, then the name of your RTX 3060.

## 7. Run the fusion notebook

1. In VS Code, use **File > Open Folder** and choose `C:\ml-projet`.
2. Open `notebooks\Fusion_DESKTOP.ipynb`.
3. Click **Select Kernel** at the top right and choose `.venv`.
4. Run everything as it is (`PARTIE_B = False`). This trains the 15 models on the 9 datasets, in about 5 to 20 minutes.

The results are in `reports\`. The main file is `resultats_tous.csv`.

## 8. Run the image part on the GPU

In section A0.1:

1. Set `PARTIE_B = True` and `MODE = "rapide"`, restart the kernel and run everything. This tests training on your GPU with a tiny sample.
2. Set `MODE = "complet"`, restart the kernel and run everything.

Check two messages:

- **B0** shows the name of the RTX 3060, not `processeur`.
- **B1.4** shows `Découpage : mêmes effectifs que pour le premier entraînement`.

| Case | Time (estimate) |
|---|---|
| Detectors already in `models\runs_complet\` | Under 1 hour |
| No detectors: all 4 are trained | 5 to 9 hours |

For a long training, turn off sleep in **Settings > System > Power**, and pause Windows updates. If it stops, run it again: finished detectors are skipped, but the one in progress starts over.

**Back up `models\runs_complet\` when it is done.**

## 9. Update the project later

```powershell
cd C:\ml-projet
git pull
```

Running a notebook changes its file. If `git pull` refuses because of that, either commit your version first, or discard your changes to that notebook with `git restore notebooks\Fusion_DESKTOP.ipynb`. Your results in `reports\` stay on disk.

## Linux laptop (no NVIDIA GPU)

For the HP 840 G3 on Fedora and the `_LAPTOP` notebooks. In a terminal:

```bash
git clone https://github.com/Malek720/ml-projet.git
cd ml-projet
python3.12 -m venv .venv          # if it is missing: sudo dnf install python3.12
source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-peau.txt
```

1. Add the data as in step 3.2.
2. In VS Code, open `notebooks/Fusion_LAPTOP.ipynb`, choose the `.venv` kernel and run everything. It takes about 5 to 20 minutes the first time.
3. For the image part, put the trained detectors in `models/runs_complet/`, then set `PARTIE_B = True` and keep `MODE = "charger"`. Expect 1 to 3 hours (estimate). This PC loads the detectors but is too slow to train them.

## Troubleshooting

| Problem | Fix |
|---|---|
| `torch.cuda.is_available()` prints `False` | The CPU version is installed. Run `pip uninstall -y torch torchvision`, then repeat step 5 |
| `CUDA out of memory` | Close games and browsers. Then, in B0, set `BATCH_DETR = 4` and `BATCH_TV = 2` |
| `The paging file is too small` (WinError 1455) or `DataLoader worker exited` | In B0, set `WORKERS = 0`. It is slower but more reliable |
| `DLL load failed` or `WinError 126` | Install the [Visual C++ Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe) and restart |
| `.venv` is not in the kernel list | Press `Ctrl+Shift+P`, run **Python: Select Interpreter**, and choose `.venv\Scripts\python.exe` |
| `Dossier data/raw introuvable` | Open the `C:\ml-projet` folder itself in VS Code, and check that `data\raw` exists |
| The notebook trains a detector you already copied | Its `fini.txt` is missing. Copy the whole model folder again |
| `Jeux à ajouter à la main` or `Téléchargez ces jeux à la main` | A dataset could not be downloaded. Open the link in the message, download the CSV and put it in the folder it names |
| `Aucun modèle dans models/runs_complet` | `MODE = "charger"` needs trained detectors. Add them, or train them with `"complet"` on a GPU |
| `PAS DE MASQUES` | The masks are not in `data\raw\`, or the zip was not extracted |
| B1.4 prints `ATTENTION` | Images, masks or the metadata file are missing or changed. Fix this before using the scores |
