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

| Notebook | Use |
|---|---|
| `Peau_Complet_Local.ipynb` | Main notebook, run on the laptop |
| `Peau_Complet_Local_DESKTOP.ipynb` | Copy of the main notebook for the desktop with the RTX 3060 |

## Data

Put these files in `data/raw/`. The notebook only reads this folder and never changes it.

| File or folder | Used for |
|---|---|
| `HAM10000_metadata.csv` | Parts A and B |
| `HAM10000_images_part_1/`, `HAM10000_images_part_2/` | Part B. Duplicate lowercase folders are harmless |
| `dermatology.data` | Part A. `dermatology.names` describes its columns |
| `HAM10000_segmentations_lesion_tschandl/` | Part B, optional but recommended: lesion masks |
| `hmnist_*.csv` | Not used |

Sources:

- HAM10000 images and metadata: [Kaggle](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000)
- HAM10000 masks: [Harvard Dataverse](https://doi.org/10.7910/DVN/DBW86T), file `HAM10000_segmentations_lesion_tschandl.zip`
- Dermatology: [UCI](https://archive.ics.uci.edu/dataset/33/dermatology)

**Without the masks**, the notebook guesses each bounding box from the colour of the lesion. Those boxes are approximate, and so are the detection scores. Add the masks before any long training.

## Setup

Run these from the project root:

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
```

Install PyTorch first:

```bash
# Laptop, no NVIDIA GPU
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

On the desktop, get the CUDA command from the [PyTorch selector](https://pytorch.org/get-started/locally/), then check that this prints `True`:

```bash
python -c "import torch; print(torch.cuda.is_available())"
```

Then install the rest:

```bash
pip install numpy pandas matplotlib seaborn scipy scikit-learn xgboost lightgbm catboost \
            opencv-python scikit-image pyyaml ultralytics lime shap gradio ipykernel
```

The notebook was tested with Python 3.12. Its first code cell lists any missing library.

## Running the notebook

1. Open the notebook in VS Code and choose the `.venv` kernel.
2. Set `MODE` in section B0.
3. Run all the cells. The first run needs internet to download the pretrained weights.

`MODE` only affects part B. Part A always runs in full.

| `MODE` | What it does | Where to run it |
|---|---|---|
| `"rapide"` | Tiny YOLO26 training to check that everything works. **Ignore the scores** | Laptop or desktop |
| `"local"` | YOLO26 on about 2,000 images at 320 px, without a GPU | Laptop, overnight |
| `"complet"` | Full training of the 4 detectors on all images at 640 px. Needs an NVIDIA GPU | Desktop |
| `"kaggle"` | Loads the models already trained in `models/runs_complet/`. No training | Laptop |

The 4 detectors are YOLO26, RT-DETR, Faster R-CNN and RetinaNet.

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
| `runs_complet/` | Models from `"complet"`, also read by `"kaggle"` |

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
| Everything in part B, for example after adding the masks | The whole `models/runs_<MODE>/` folder |

For `"complet"` and `"kaggle"`, the folder is `runs_complet/`.

## Using two PCs

**Laptop to desktop:** copy the project without `.venv/`, `models/runs_rapide/` and `data/processed/yolo/`. Run `"rapide"` once to check the GPU, then `"complet"`.

**Desktop to laptop:** copy back `models/runs_complet/` and the `reports/` files with `complet` in their name. Then use `MODE = "kaggle"` on the laptop for the heatmaps and the interface.

In `"kaggle"` mode, the laptop evaluates only about 60 images. The scores to report are those from `"complet"`.

Do not run two copies of the notebook at the same time on the same PC: they share `data/processed/yolo/`.

## Prediction interface

In section B7, set `LANCER = True` and run the cell. The page opens at `http://127.0.0.1:7860` and is only reachable from this PC.

## Known limits

- Part A uses only age, sex and body location for HAM10000, with one row per lesion. It cannot reach the 100% reported in the article.
- The classes are very unbalanced: most lesions are moles (`nv`).
- There is a single data split and a single random seed.
- Parts A and B cannot be compared directly, because they do not use the same information or the same test patients.

## Reference

Mahajan P., Uddin S., Hajati F., Moni M.A., Gide E. (2024). *A comparative evaluation of machine learning ensemble approaches for disease prediction using multiple datasets.* Health and Technology 14(3), 597-613. https://doi.org/10.1007/s12553-024-00835-w