# waste-vision-pipeline

Drop a photo of trash into a folder and it gets classified and logged to Google Sheets automatically. A dashboard in the same spreadsheet updates as new rows come in.

I built this to practice the whole flow end to end: training an image classifier, wrapping it in something that runs on its own, and putting the results somewhere non-technical people can actually look at.

![dashboard](docs/dashboard.png)

## How it works

```
photo → incoming/ → watcher.py → TensorFlow model → Google Sheets → dashboard (Apps Script)
```

- `watcher.py` listens for new files in `incoming/` using `watchdog` (file system events, no polling).
- Each image goes through a MobileNetV2 model fine-tuned on 6 classes: cardboard, glass, metal, paper, plastic, trash.
- If the top prediction has confidence ≥ 0.85 the row is marked `auto_labeled`, otherwise `needs_review`. The second-best guess is stored too, which helps when reviewing.
- Results are appended to the `predictions` sheet. Duplicates are skipped by hashing file contents, so re-running or renaming a file doesn't create a second row.
- If Google Sheets can't be reached, results are held in memory and retried every few seconds instead of crashing the watcher.
- Every training run is logged to a separate `training_log` sheet with its metrics, so you can compare models over time.
- The dashboard is built with TypeScript (Apps Script, deployed with clasp). All numbers are sheet formulas, so it refreshes by itself when the watcher writes new rows.

## Model

Dataset: [Garbage Classification](https://www.kaggle.com/datasets/asdasdasasdas/garbage-classification) on Kaggle. 2,527 images, all 512×384, no corrupt files. The classes are imbalanced: paper has 594 images, trash only 137.

![class distribution](model/outputs/eda/class_distribution.png)

Training setup:

- MobileNetV2 pretrained on ImageNet, 224×224 input
- Stratified 70/15/15 split with a fixed seed
- Phase 1: frozen base, train the classifier head (lr 1e-3)
- Phase 2: unfreeze the last 40 layers and fine-tune (lr 1e-5)
- Class weights to compensate for the small trash class
- Light augmentation (flip, rotation, zoom, contrast)

I picked MobileNetV2 over something like ResNet50 because the model runs continuously in the watcher, and a ~23 MB model loads and predicts fast on CPU.

### Results (test set, 380 images)

| | |
|---|---|
| Accuracy | 84.5% |
| Macro F1 | 0.827 |

| Class | Precision | Recall | F1 |
|---|---|---|---|
| cardboard | 0.96 | 0.83 | 0.89 |
| glass | 0.87 | 0.80 | 0.84 |
| metal | 0.80 | 0.89 | 0.84 |
| paper | 0.87 | 0.91 | 0.89 |
| plastic | 0.81 | 0.81 | 0.81 |
| trash | 0.65 | 0.75 | 0.70 |

![confusion matrix](model/outputs/evaluate/confusion_matrix.png)

The most common mistake is glass predicted as plastic, which makes sense since clear bottles look alike. Trash is the weakest class, mostly because there isn't much of it.

### Choosing the threshold

Not every prediction should be trusted equally, so I looked at how accuracy changes if only confident predictions are auto-labeled:

| Threshold | Auto-labeled | Accuracy on those |
|---|---|---|
| 0.70 | 83% | 92% |
| 0.85 | 70% | 95.5% |
| 0.90 | 65% | 97% |

At 0.85, about 70% of images are labeled without a human and those are right ~95% of the time. The rest go to review. The threshold is picked automatically at the end of training using the same rule.

![threshold trade-off](model/outputs/evaluate/threshold_tradeoff.png)

## Project structure

```
model/
  01_eda.py            dataset checks and plots
  02_train.py          training, saves model + logs run to training_log
  03_evaluate.ipynb    metrics, confusion matrix, threshold analysis
  artifacts/           active model, labels, split, config
  runs/                copy of every training run
system/
  predict.py           inference (also usable from the command line)
  watcher.py           watches incoming/ and auto-labels new photos
  results_store.py     writes to Google Sheets or a local Excel file
  setup_gsheets.py     creates the sheets and checks the connection
dashboard/
  src/                 Apps Script dashboard in TypeScript
```

## Running it

Tested with Python 3.13, TensorFlow 2.22 and Node.js 24.

**1. Install and get the data**

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
```

Download the dataset from Kaggle and put the six class folders directly in `data/` (`data/cardboard/`, `data/glass/`, ...).

**2. Train**

```bash
python model/01_eda.py
python model/02_train.py
```

Then open `model/03_evaluate.ipynb` for the full evaluation. Training takes around 10–15 minutes on CPU.

**3. Connect Google Sheets**

- Create a Google Cloud project, enable the Google Sheets API and Google Drive API
- Create a service account and download its JSON key into `credentials/`
- Create an empty Google Sheet and share it with the service account email as Editor
- Copy `.env.example` to `.env` and fill in `SPREADSHEET_ID` and the key path

```bash
python system/setup_gsheets.py
```

If you just want to try it locally, set `RESULT_STORE=excel` in `.env` and results go to `results/garbage_results.xlsx` instead.

**4. Run the watcher**

```bash
python system/watcher.py
```

Leave it running and drop images into `incoming/`.

**5. Dashboard**

Turn on the Apps Script API at https://script.google.com/home/usersettings, then:

```bash
cd dashboard
npm install
npx clasp login
npx clasp create-script --title "Waste Dashboard" --parentId <SPREADSHEET_ID> --rootDir build
npm run push
```

Reload the spreadsheet and run **Dashboard → Rebuild dashboard** from the menu.

## Limitations

- The dataset photos have plain backgrounds and good lighting. Real phone photos with messy backgrounds get noticeably lower confidence, so a lot of them end up in `needs_review`.
- A high confidence score doesn't guarantee a correct label. Some mistakes come in at 99%.
- The watcher needs the machine to stay on. Moving it to a cloud service that reads from Google Drive would be the next step.

## Ideas

- Use the `reviewed_label` column (filled in during manual review) as new training data
- Try EfficientNetB0 or a higher fine-tuning learning rate
- Pull images from a Google Drive folder instead of a local folder
