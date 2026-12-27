# Kaggle setup

For `notebooks/Fusion_KAGGLE.ipynb`. Nothing to install on your PC.

| What you run | Accelerator | Time (estimate) |
|---|---|---|
| Part A only: 15 models on 9 datasets | None | 10 to 30 min |
| Part A + image part, detectors already trained | GPU T4 x2 | 1 to 2 h |
| Part A + image part, training the 4 detectors | GPU T4 x2 | 8 to 10 h |

**Kaggle's limits:** a session stops after 12 hours, and the GPU quota is about 30 hours per week. Check your remaining quota before a long training.

## 1. Import the notebook

1. Sign in to [kaggle.com](https://www.kaggle.com). Your phone number must be verified to use the internet and the GPU in notebooks (**Settings > Phone verification**).
2. Choose **Create > Notebook**, then **File > Import Notebook**.
3. Upload `Fusion_KAGGLE.ipynb`.
4. In the right panel, turn **Internet** on.

## 2. Add the datasets

In the right panel, click **Add Input** and search for:

| Dataset | Needed for |
|---|---|
| [Skin Cancer MNIST: HAM10000](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000), by K Scott Mader | Parts A and B |
| [Skin cancer: HAM10000](https://www.kaggle.com/datasets/surajghuwalewala/ham1000-segmentation-and-classification), by Suraj Ghuwalewala | Part B only: the masks |

You do not need to upload anything from your PC. The diabetes, kidney and Dermatology tables are downloaded by the notebook.

## 3. Run part A

1. Leave `PARTIE_B = False` in section A0.1, and the accelerator on **None**.
2. Click **Run All**. Section A0.3 lists the datasets it found.

## 4. Run the image part (optional)

First, a quick test:

1. Choose **Accelerator > GPU T4 x2**.
2. In section A0.1, set `PARTIE_B = True` and `MODE = "rapide"`, then **Run All**. The scores mean nothing: this only checks that everything works.
3. In section B1.1, check that you see `Masques : 10015 / 10015`.

Then the real training:

1. Set `MODE = "complet"`.
2. Click **Save Version**, choose **Save & Run All (Commit)**, and check in the advanced settings that the GPU is used.
3. You can close the page: it runs on Kaggle's servers.

**Do not train in the interactive editor.** It stops when you are inactive, and its files can be lost.

### If you already have trained detectors

1. Zip the `runs_complet` folder, including the `fini.txt` and `essai_*.csv` files.
2. On Kaggle, choose **Create > Dataset**, upload the zip and keep it private.
3. Add it to the notebook with **Add Input**, and keep `MODE = "complet"`.

Section B0 prints `Modèles repris de ...`. The detectors are then only evaluated, not trained.

### If 12 hours is not enough

Train in two versions:

1. In section B0, change the `MODELES = ...` line to `MODELES = ["YOLO26", "RT-DETR"]`, then **Save & Run All**.
2. When it is finished, use **Add Input** to add that notebook's own output.
3. Put the original `MODELES` line back, then **Save & Run All** again. The first two detectors are reused, and only the other two are trained.

## 5. Download the results

Open the finished version and its **Output** tab:

| File | Content | Where to put it on your PC |
|---|---|---|
| `reports.zip` | All tables and figures | Unzip into `reports/` |
| `runs_complet.zip` | The trained detectors (after `"complet"`) | Unzip into `models/` |

**Back up `runs_complet.zip`.** With it, neither PC has to train the detectors.

Unzipping `reports.zip` replaces files with the same name, such as `resultats_tous.csv`.

## 6. Add heart and liver

1. Put `resultats_coeur.csv` and `resultats_foie.csv` in a private Kaggle dataset.
2. Add it with **Add Input**, and run the notebook again.

Section A6 lists what was added. The format is described in "Adding heart and liver" in `README.md`.

## Download only the masks for your PC

The full dataset is 3 GB, but the masks alone are small. In a new Kaggle notebook, add **Skin cancer: HAM10000** by Suraj Ghuwalewala, then run:

```python
import glob, os, zipfile
masks = glob.glob("/kaggle/input/**/ISIC_*.png", recursive=True)
with zipfile.ZipFile("/kaggle/working/masks.zip", "w") as z:
    for p in masks:
        z.write(p, "HAM10000_segmentations_lesion_tschandl/" + os.path.basename(p))
print(len(masks), "masks")
```

It can take 5 to 10 minutes. When it prints `10015 masks`, download `masks.zip` and unzip it into `data/raw/`.

## Troubleshooting

| Problem | Fix |
|---|---|
| `Téléchargement impossible` | Turn **Internet** on, then run the cell again |
| `Jeux à ajouter à la main` | Add the dataset in the message with **Add Input** |
| `Le mode complet demande un GPU` | Choose **Accelerator > GPU T4 x2** |
| `Aucune image ISIC_*.jpg` | Add the K Scott Mader dataset |
| `PAS DE MASQUES` | Add the Suraj Ghuwalewala dataset. Without masks, the boxes are only approximate |
| `CUDA out of memory` | In B0, set `BATCH_DETR = 4` and `BATCH_TV = 2` |
| B1.4 prints `ATTENTION` | The test set is not the one from the first training. Only matters if you load detectors trained elsewhere |
| A detector you added is trained again | Its `fini.txt` is missing from the dataset you uploaded |
| The files are gone | They came from an interactive session. Use **Save Version > Save & Run All** |
