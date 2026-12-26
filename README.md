# ml-projet

Skin disease prediction and skin lesion detection. The project has two parts, both in the same notebook:

| Part | Data | What it does |
|---|---|---|
| **A** | HAM10000 (metadata table) and Dermatology (UCI) | Compares 15 ensemble models (bagging, boosting, stacking), following Mahajan et al. (2024) |
| **B** | HAM10000 (images) | Finds the lesion, predicts one of 7 diagnoses and explains the decision. This is an extension, not in the article |

Part C of the notebook puts the results of A and B side by side.

> This is a learning project. It is not a medical device and does not replace a doctor.

## Structure

- `data/raw/` — Original, unmodified datasets
- `data/processed/` — Cleaned/transformed datasets, cache and image splits
- `notebooks/` — Jupyter notebooks (`.ipynb`) for EDA and modeling
- `src/` — Reusable Python modules/scripts
- `models/` — Pretrained weights and trained models
- `reports/` — Result tables (`.csv`)
- `reports/figures/` — Exported charts

### Notebooks

| Notebook | Runs on | `MODE` set to |
|---|---|---|
| `malek-et-amine_LAPTOP.ipynb` | HP 840 G3, Fedora, no NVIDIA GPU | `"kaggle"`: loads the trained detectors |
| `malek-et-amine_DESKTOP.ipynb` | Windows, i5-12400F, RTX 3060 | `"complet"`: full evaluation, trains only what is missing |

Both are local versions of the Kaggle notebook `malek-et-amine`, which was used for the full training. They replace `Peau_Complet_Local.ipynb` and `Peau_Complet_Local_DESKTOP.ipynb`.

### Other files

- `SETUP_WINDOWS.md` — Step-by-step installation on the Windows desktop with the NVIDIA GPU
- `requirements-peau.txt` — Libraries for these notebooks, except PyTorch

## Results

From the full run on Kaggle (all images, real lesion masks, Tesla T4).

### Part A: best model per dataset (by F1)

| Dataset | Best model | Accuracy | F1 | AUC | Always predicting the largest class |
|---|---|---|---|---|---|
| HAM10000 (D15) | XGBoost | 74.4% | 67.7% | 82.3% | 72.3% |
| Dermatology (D16) | Random Forest | 98.6% | 98.6% | 99.7% | 31.1% |

On HAM10000, the models barely beat the simplest possible guess: age, sex and body location are not enough to recognise the disease.

### Part B: detectors on the test set (2,008 images)

| Model | mAP@50 | mAP@50:95 | Diagnosis accuracy | Macro-F1 | Melanoma recall | Training (min) |
|---|---|---|---|---|---|---|
| YOLO26 | 59.9 | 45.1 | 79.1 | 66.7 | **69.5** | 72 |
| RT-DETR | 62.7 | 44.1 | 79.1 | 65.0 | 68.1 | 153 |
| **Faster R-CNN** | **78.3** | **59.1** | **85.1** | **75.3** | 60.0 | 125 |
| RetinaNet | 76.0 | 58.7 | 84.7 | 72.2 | 51.4 | 78 |

Scores are in %. Faster R-CNN was selected on the validation set. All four use the sharpening filter (`nettete`). MixUp was used for YOLO26 and RT-DETR only.

**Main weakness:** Faster R-CNN recognises only 60% of melanomas, and calls 59 of the 210 test melanomas a mole. The best detector overall is not the best one for melanoma.

**Robustness:** every image degradation lowers mAP@50. JPEG compression (36.3) and noise (37.7) hurt most, against 78.3 on the original images.

## Data

Put these files in `data/raw/`. The notebook only reads this folder and never changes it.

| File or folder | Used for |
|---|---|
| `HAM10000_metadata.csv` | Parts A and B |
| `HAM10000_images_part_1/`, `HAM10000_images_part_2/` | Part B. Duplicate lowercase folders are harmless |
| `dermatology.data` | Part A. `dermatology.names` describes its columns |
| `HAM10000_segmentations_lesion_tschandl/` | Part B: lesion masks. **Needed to compare with the results above** |
| `hmnist_*.csv` | Not used |

Do not commit `data/raw/`, `models/` or `.venv/` to Git: they are too large.

Sources:

- HAM10000 images and metadata: [Kaggle](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000)
- HAM10000 masks: [Harvard Dataverse](https://doi.org/10.7910/DVN/DBW86T), file `HAM10000_segmentations_lesion_tschandl.zip`
- Dermatology: [UCI](https://archive.ics.uci.edu/dataset/33/dermatology)

**Without the masks**, the notebook guesses each bounding box from the colour of the lesion. Those boxes are approximate. The Kaggle models were trained with real masks, so evaluating them against guessed boxes gives wrong scores.

## Setup

**Windows desktop:** follow `SETUP_WINDOWS.md`.

**Fedora laptop**, from the project root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-peau.txt
```

If the laptop's `.venv` already ran the earlier notebook, there is nothing to install. The notebooks were tested with Python 3.12, and the first code cell lists any missing library.

## Trained models from Kaggle

The detectors were trained on Kaggle, so neither PC has to train them again. Download the `runs_complet` folder from the Kaggle notebook's output and put it in `models/`:

```
models/runs_complet/
├── YOLO26/          weights/best.pt, fini.txt
├── RT-DETR/         weights/best.pt, fini.txt
├── Faster_R-CNN/    best.pt, fini.txt
├── RetinaNet/       best.pt, fini.txt
└── essai_*.csv      7 files
```

- `fini.txt` marks a model as finished. Without it, `"complet"` trains that model again.
- `essai_*.csv` hold the filter and augmentation trials. The notebook reads them to apply the same filter as during training.

## Running the notebook

1. Open the notebook in VS Code and choose the `.venv` kernel.
2. Check `MODE` in section B0. It is already set for each PC.
3. Run all the cells.

`MODE` only affects part B. Part A always runs in full.

| `MODE` | What it does | Where to run it |
|---|---|---|
| `"rapide"` | Tiny YOLO26 training to check that everything works. **Ignore the scores** | Laptop or desktop |
| `"local"` | YOLO26 on about 2,000 images at 320 px, without a GPU | Laptop, overnight |
| `"complet"` | The 4 detectors on all images at 640 px. Models already in `models/runs_complet/` are only evaluated; missing ones are trained. Needs an NVIDIA GPU | Desktop |
| `"kaggle"` | Loads the models already trained in `models/runs_complet/`. No training, about 40 test images | Laptop |

The first run needs internet: it may download pretrained weights.

In section B1.4, the notebook compares its test set with Kaggle's. If it prints `ATTENTION`, some test images may have been used for training on Kaggle, so do not trust those scores.

## Generated files

`<MODE>` is the mode used for the run, so results from different modes do not overwrite each other.

### Result tables: `reports/`

| File | Content |
|---|---|
| `resultats_peau.csv` | Part A: **the file to give to the group** (15 models × 2 datasets, 6 metrics) |
| `all_results.csv` | Part A: same scores, plus cross-validation accuracy, training time and best settings |
| `resultats_detection_<MODE>.csv` | Part B: test scores of each detector |
| `robustesse_<MODE>.csv` | Part B: scores on degraded images (blur, noise, low light...) |

### Part A figures: `reports/figures/partie_A/`

| File | Content |
|---|---|
| `A2_exploration.png` | Class distribution, age and correlations |
| `A8_heatmaps.png` | Scores of every model for each metric |
| `A8_victoires_rpi.png` | Wins per model and per family, RPI |
| `A8_familles.png` | Bagging, boosting and stacking compared |
| `A8_roc_pr.png` | ROC and precision-recall curves |
| `A8_confusion.png` | Confusion matrices |
| `A9_article.png` | Our accuracy against the article's |

### Part B figures: `reports/figures/partie_B_<MODE>/`

| File | Content |
|---|---|
| `B01_classes.png` | Class distribution |
| `B02_boxes.png`, `B03_boxes_stats.png` | Example boxes, their size and position |
| `B04_filtres.png` | Image filters |
| `B05_augmentation.png` | Augmented training images |
| `B06_comparaison_test.png` | Detectors compared on the test set |
| `B07_matrice_confusion.png` | Confusion matrix of the selected detector |
| `B08_robustesse.png` | Effect of degraded images |
| `B09_xai_cam.png` | EigenCAM, Grad-CAM and occlusion heatmaps |
| `B10_lime_shap.png` | LIME and SHAP explanations |
| `B11_demo.png` | Example of the interface output |

### Models: `models/`

| Folder | Content |
|---|---|
| `pretrained/` | Downloaded weights |
| `runs_rapide/` | Models from `"rapide"` |
| `runs_local/` | Models from `"local"` |
| `runs_complet/` | Fully trained models, from Kaggle or from `"complet"` |

Inside a `runs_*` folder:

- YOLO26 and RT-DETR: `<model>/weights/best.pt`, with training curves next to the `weights/` folder
- Faster R-CNN and RetinaNet: `Faster_R-CNN/best.pt` and `RetinaNet/best.pt`
- `essai_*.csv`: scores of the filter and augmentation trials

### Intermediate files: `data/processed/`

| File or folder | Content |
|---|---|
| `D15_ham10000.csv`, `D16_dermatology.csv` | The two tables used by part A |
| `cache_partie_A/` | One saved result per model and dataset (30 files) |
| `manifest_<MODE>.csv` | Box and train/validation/test split of each image |
| `yolo/` | Images and labels in YOLO format, rebuilt on every run |

### Saved only inside the notebook

The RPI table (15), the wins and p-values (16), the family comparison and the data leak table (A10) are not exported. Save the notebook after a run to keep them.

## Starting again from scratch

Finished work is reused, so a second run is much faster. Delete the matching files to force a new calculation:

| To redo | Delete |
|---|---|
| Part A, after changing a model, a grid or the cleaning | `data/processed/cache_partie_A/` |
| One detector | Its folder in `models/runs_<MODE>/` |
| Everything in part B | The whole `models/runs_<MODE>/` folder |

For `"complet"` and `"kaggle"`, the folder is `runs_complet/`. **Keep a backup of it**: training everything again takes several hours on the desktop.

## Using two PCs

**To the desktop:** copy the project without `.venv/`, `models/runs_rapide/` and `data/processed/yolo/`, then follow `SETUP_WINDOWS.md`.

**Back to the laptop:** copy the `reports/` files with `complet` in their name. They hold the scores and figures for the report. The laptop's own files have `kaggle` in their name, so nothing is overwritten.

In `"kaggle"` mode, the laptop evaluates only about 40 images, so its scores are only a check.

Do not run two copies of the notebook at the same time on the same PC: they share `data/processed/yolo/`.

## Prediction interface

In section B7, set `LANCER = True` and run the cell. The page opens at `http://127.0.0.1:7860` and is only reachable from this PC.

## Known limits

- Part A uses only age, sex and body location for HAM10000, with one row per lesion. It cannot reach the 100% reported in the article.
- The classes are very unbalanced: most lesions are moles (`nv`).
- Melanoma recall is too low for any real use.
- There is a single data split and a single random seed.
- Parts A and B cannot be compared directly, because they do not use the same information or the same test patients.

## Reference

Mahajan P., Uddin S., Hajati F., Moni M.A., Gide E. (2024). *A comparative evaluation of machine learning ensemble approaches for disease prediction using multiple datasets.* Health and Technology 14(3), 597-613. https://doi.org/10.1007/s12553-024-00835-w
