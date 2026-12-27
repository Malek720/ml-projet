# ml-projet

Disease prediction with ensemble learning, following Mahajan et al. (2024): 15 models (bagging, boosting, stacking) compared with the same protocol on several diseases.

**Start with the fusion notebook**: it covers every disease with one shared pipeline.

| Disease | Datasets | Status |
|---|---|---|
| **Diabetes** | D8, D9, D10, and D11 (optional) | In the fusion |
| **Kidney** | D12, D13, D14 | In the fusion |
| **Skin** | D15, D16 | In the fusion |
| **Heart, liver** | D1 to D7 | Not trained here. Their results are added automatically when available |

The project also has an extension that is not in the article: finding skin lesions on the HAM10000 images, predicting one of 7 diagnoses and explaining the decision (part B).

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

| Notebook | Content |
|---|---|
| **`Fusion_*.ipynb`** | **Everything: 15 models × 9 datasets, overall comparison, and the optional image part** |
| `Diabete_Ensemble_Learning*.ipynb` | Diabetes only |
| `Rein_Ensemble_Learning*.ipynb` | Kidney only |
| `malek-et-amine_peau_*.ipynb` | Skin only: 15 models and image detection |

Each one exists in three versions:

- **`LAPTOP`**: HP 840 G3, Fedora, no NVIDIA GPU
- **`DESKTOP`**: Windows, i5-12400F, RTX 3060
- **`KAGGLE`**: runs on kaggle.com

The separate notebooks are still useful to present one disease in detail. They give exactly the same scores as the fusion and share its cache, so nothing is trained twice on the same PC.

### Other files

- `SETUP_WINDOWS.md` — Step-by-step installation on the Windows desktop with the NVIDIA GPU
- `requirements-peau.txt` — Libraries for all these notebooks, except PyTorch

## Skin results (first full training)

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

The notebooks never change a file that is already in `data/raw/`.

### Diabetes and kidney

Nothing to prepare: missing datasets are downloaded on the first run (internet needed) and kept in `data/raw/diabete/` and `data/raw/rein/`. If a download fails, get the file from the link below and put it in that folder. The file name does not matter, because the notebook recognises each file by its columns.

| ID | Dataset | Source | Folder |
|---|---|---|---|
| D8 | Early-stage diabetes risk prediction | [UCI 529](https://archive.ics.uci.edu/dataset/529) | `data/raw/diabete/` |
| D9 | Diabetes (Pima) | [Kaggle](https://www.kaggle.com/datasets/abdallamahgoub/diabetes) | `data/raw/diabete/` |
| D10 | Diabetes Dataset 2019 | [Kaggle](https://www.kaggle.com/datasets/tigganeha4/diabetes-dataset-2019) | `data/raw/diabete/` |
| D11 | Diabetic Retinopathy Debrecen (optional) | [UCI 329](https://archive.ics.uci.edu/dataset/329) | `data/raw/diabete/` (`messidor_features.arff`) |
| D12 | Chronic Kidney Dataset | [Kaggle](https://www.kaggle.com/datasets/mansoordaku/ckdisease) | `data/raw/rein/` |
| D13 | Chronic Kidney Disease | [Kaggle](https://www.kaggle.com/datasets/abhia1999/chronic-kidney-disease) | `data/raw/rein/` |
| D14 | Kidney Stone Dataset | [Kaggle](https://www.kaggle.com/datasets/harshghadiya/kidneystone) | `data/raw/rein/` |

### Skin

Put these files directly in `data/raw/`:

| File or folder | Used for |
|---|---|
| `HAM10000_metadata.csv` | Parts A and B |
| `HAM10000_images_part_1/`, `HAM10000_images_part_2/` | Part B. Duplicate lowercase folders are harmless |
| `dermatology.data` | Part A. `dermatology.names` describes its columns |
| `HAM10000_segmentations_lesion_tschandl/` | Part B: lesion masks. **Needed to compare with the results above** |
| `hmnist_*.csv` | Not used |

The contents of `data/raw/`, `data/processed/` and `models/` are not in Git, because they are too large. See "After cloning the project".

Sources:

- HAM10000 images and metadata: [Kaggle](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000)
- HAM10000 masks: [Harvard Dataverse](https://doi.org/10.7910/DVN/DBW86T), file `HAM10000_segmentations_lesion_tschandl.zip`
- Dermatology: [UCI](https://archive.ics.uci.edu/dataset/33/dermatology)

**Without the masks**, the notebook guesses each bounding box from the colour of the lesion. Those boxes are approximate. The Kaggle models were trained with real masks, so evaluating them against guessed boxes gives wrong scores.

## After cloning the project

Git only contains the code, the documentation, the results in `reports/`, and the empty folders. Add the rest by hand:

1. Put the datasets in `data/raw/`, as described in "Data" above. Missing diabetes and kidney files are downloaded on the first run.
2. Optional: put the trained detectors in `models/runs_complet/`.
3. Create the environment, as described in "Setup" below.

`data/processed/` fills itself when you run a notebook. The `.gitkeep` files are empty: they only make Git keep the folders, so do not delete them.

## Setup

**Windows desktop:** follow `SETUP_WINDOWS.md`.

**Fedora laptop**, from the project root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements-peau.txt
```

If the laptop's `.venv` already ran the skin notebook, only `kagglehub` may be missing: `pip install kagglehub`. The notebooks were tested with Python 3.12, and the first code cell lists any missing library.

## Trained detectors (image part only)

The detectors were already trained once, on Kaggle. If you get the `runs_complet` folder from that run, put it in `models/` (or add it as a Kaggle Input) and nothing has to be trained again. Otherwise, train them with `MODE = "complet"`.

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

## Running the fusion

1. Open the project folder in VS Code, then the notebook, and choose the `.venv` kernel.
2. Check the settings in section A0.1. It is the only cell to change.
3. Run all the cells.

| Setting | Meaning |
|---|---|
| `MALADIES` | Diseases to train: `"Diabete"`, `"Rein"`, `"Peau"` |
| `PARTIE_B` | `False` skips the image part. `True` runs it after part A |
| `MODE` | What the image part does (table below) |

**Run it with `PARTIE_B = False` first.** Part A takes about 5 to 20 minutes the first time, then uses its cache.

### The image part: `MODE`

| `MODE` | What it does | Where |
|---|---|---|
| `"rapide"` | Tiny YOLO26 training to check that everything works. **Ignore the scores** | Anywhere |
| `"local"` | YOLO26 on about 2,000 images at 320 px | PC without a GPU, overnight |
| `"complet"` | Trains the 4 detectors on all images, then evaluates them. Detectors already in `models/runs_complet/` are not trained again | RTX 3060 (about 5 to 9 h) or Kaggle (about 8 to 10 h) |
| `"charger"` | Loads the detectors in `models/runs_complet/`, no training, about 40 test images | Laptop |

The 4 detectors are YOLO26, RT-DETR, Faster R-CNN and RetinaNet. In the separate skin notebooks, `"charger"` is called `"kaggle"`.

In section B1.4, the notebook compares its test set with the one of the first full training. If it prints `ATTENTION`, do not trust the scores of models loaded from that training.

### On Kaggle

1. Import `Fusion_KAGGLE.ipynb` and turn **Internet** on.
2. **Add Input**: [Skin Cancer MNIST: HAM10000](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000). The other tables are downloaded if they are missing.
3. For part B, also add the [masks](https://www.kaggle.com/datasets/surajghuwalewala/ham1000-segmentation-and-classification), choose **GPU T4 x2** and set `PARTIE_B = True`.
4. Use **Save Version > Save & Run All**. Files from an interactive session can be lost when it closes.
5. In the version's **Output** tab, download `reports.zip` and, after a training, `runs_complet.zip`.

### Adding heart and liver

Put `resultats_coeur.csv` and `resultats_foie.csv` in `reports/` (on Kaggle, add them as an Input), then run the fusion again. Each dataset needs:

- the columns `maladie, jeu, famille, modele, Accuracy, Precision, Recall, F1, AUC, AUPRC`
- all 15 models, with the same names as ours
- a dataset name that is not already used (D1 to D7)

Section A6 lists what was added, and explains why a dataset was ignored.

## Generated files

Each disease has its own file names, so the notebooks never overwrite each other's results. `<MODE>` is the skin notebook's mode.

### Result tables: `reports/`

**Files for the group**, with the same columns for every disease (`maladie, jeu, famille, modele, Accuracy, Precision, Recall, F1, AUC, AUPRC`):

| File | Content |
|---|---|
| `resultats_diabete.csv` | Diabetes: 15 models × 3 or 4 datasets |
| `resultats_rein.csv` | Kidney: 15 models × 3 datasets |
| `resultats_peau.csv` | Skin: 15 models × 2 datasets |
| `resultats_tous.csv` | All diseases together, including other groups' results (fusion) |

**Other tables:**

| File | Content |
|---|---|
| `all_results_fusion.csv` | Fusion: our scores, plus cross-validation accuracy, training time and best settings |
| `tableau15_rpi.csv`, `tableau16_victoires.csv`, `victoires_par_famille.csv` | Fusion: RPI, wins per model, wins per family |
| `verifications_fuites.csv`, `verifications_stabilite.csv` | Fusion: effect of data leaks, and stability over 50 tests |
| `all_results_diabete.csv`, `all_results_rein.csv`, `all_results.csv` (skin) | The same as `all_results_fusion.csv`, from the separate notebooks |
| `resultats_detection_<MODE>.csv` | Skin part B: test scores of each detector |
| `robustesse_<MODE>.csv` | Skin part B: scores on degraded images (blur, noise, low light...) |

### Fusion figures: `reports/figures/fusion/`

| File | Content |
|---|---|
| `A2_classes.png`, `A2_correlations.png` | Class distribution and correlations of each dataset |
| `A6_familles_par_maladie.png` | Bagging, boosting and stacking compared for each disease |
| `A8_heatmaps.png` | Scores of every model for each metric |
| `A8_victoires_rpi.png` | Wins per model and per family, RPI |
| `A8_familles.png` | Distribution of the scores of each family |
| `A8_roc.png`, `A8_precision_rappel.png` | ROC and precision-recall curves |
| `A8_confusion.png` | Confusion matrix of the best model for each dataset |
| `A9_article.png` | Our accuracy against the article's |

### Diabetes and kidney figures: `reports/figures/diabete/` and `reports/figures/rein/`

| File | Content |
|---|---|
| `2_exploration.png` | Class distribution and correlations |
| `8_heatmaps.png` | Scores of every model for each metric |
| `8_victoires_rpi.png` | Wins per model and per family, RPI |
| `8_familles.png` | Bagging, boosting and stacking compared |
| `8_roc_pr.png` | ROC and precision-recall curves |
| `8_confusion.png` | Confusion matrix of the best model for each dataset |
| `9_article.png` | Our accuracy against the article's |

### Skin part A figures: `reports/figures/partie_A/`

| File | Content |
|---|---|
| `A2_exploration.png` | Class distribution, age and correlations |
| `A8_heatmaps.png` | Scores of every model for each metric |
| `A8_victoires_rpi.png` | Wins per model and per family, RPI |
| `A8_familles.png` | Bagging, boosting and stacking compared |
| `A8_roc_pr.png` | ROC and precision-recall curves |
| `A8_confusion.png` | Confusion matrices |
| `A9_article.png` | Our accuracy against the article's |

### Skin part B figures: `reports/figures/partie_B_<MODE>/`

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

### Models: `models/` (skin only)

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
| `D8_*.csv` to `D16_*.csv` | The tables used by the 15 models |
| `cache_diabete/`, `cache_rein/` | One saved result per model and dataset |
| `cache_partie_A/` | The same for skin (30 files) |
| `manifest_<MODE>.csv` | Box and train/validation/test split of each image |
| `yolo/` | Images and labels in YOLO format, rebuilt on every run |

### Saved only inside the notebook

In the separate notebooks, the RPI table (15), the wins and p-values (16), the family comparison and the reliability checks are not exported. The fusion saves them, except the p-values. Save the notebook after a run to keep everything.

## Starting again from scratch

Finished work is reused, so a second run is much faster. Delete the matching files to force a new calculation:

| To redo | Delete |
|---|---|
| Diabetes, after changing the data, a model, a grid or the cleaning | `data/processed/cache_diabete/` |
| Kidney, same case | `data/processed/cache_rein/` |
| Skin part A, same case | `data/processed/cache_partie_A/` |
| One skin detector | Its folder in `models/runs_<MODE>/` |
| Everything in skin part B | The whole `models/runs_<MODE>/` folder |

For `"complet"`, `"charger"` and `"kaggle"`, the folder is `runs_complet/`. **Keep a backup of it**: training everything again takes several hours on the desktop.

## Using two PCs

**To the desktop:** copy the project without `.venv/`, `models/runs_rapide/` and `data/processed/yolo/`, then follow `SETUP_WINDOWS.md`.

**Back to the laptop:** copy the `reports/` files with `complet` in their name. They hold the skin detection scores and figures for the report. The laptop's own files have `charger` or `kaggle` in their name, so nothing is overwritten.

In these two modes, the laptop evaluates only about 40 images, so its scores are only a check.

## Prediction interface (skin)

In section B7, set `LANCER = True` and run the cell. The page opens at `http://127.0.0.1:7860` and is only reachable from this PC.

## Known limits

**All diseases**

- Metrics are computed differently for two-class datasets (the "sick" class) and for skin (weighted average over the classes).
- There is a single 80/20 split and a single random seed for the comparison of the 15 models.
- Dagging, LogitBoost and the stackings are our own implementations or choices, so some differences with the article are expected.

**Diabetes**

- D8 and D10 contain many duplicate rows. They are removed, so scores can be lower than the article's.
- In D10, `regularmedicine` may be a consequence of diabetes rather than a sign of it.

**Kidney**

- D12 and D13 may describe mostly the same patients, so they are not two independent proofs. The notebook checks this in section 10.
- D14 is very small: one mistake changes the accuracy by more than 5 points.

**Skin**

- Part A uses only age, sex and body location for HAM10000, with one row per lesion. It cannot reach the 100% reported in the article.
- The classes are very unbalanced: most lesions are moles (`nv`).
- Melanoma recall is too low for any real use.
- Parts A and B cannot be compared directly, because they do not use the same information or the same test patients.

## Reference

Mahajan P., Uddin S., Hajati F., Moni M.A., Gide E. (2024). *A comparative evaluation of machine learning ensemble approaches for disease prediction using multiple datasets.* Health and Technology 14(3), 597-613. https://doi.org/10.1007/s12553-024-00835-w
