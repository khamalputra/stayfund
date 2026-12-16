# PawLift

A zero-cost, browser-based adoption risk router and portrait card maker built for the **PetFinder.my - AI Fur Good** Kaggle hackathon.

Everything runs client-side with static hosting (`$0/month` hosting, `$0.00` inference cost per 1,000 users, and **7.5 KB** total exported ML JSON payload).

## What It Does
- **01 Shelter Intake:** Predicts each pet's probability of waiting past 100 days (`AdoptionSpeed == 4`) using a 5-fold validated tabular + cleaned TF-IDF model (`ROC-AUC 0.7259`). Explains top log-odds drivers and suggests controllable listing improvements.
- **02 Card Studio:** Analyzes any pet photo locally on HTML5 Canvas (brightness, RMS contrast, Laplacian sharpness, resolution) and exports a `1080×1350` PNG adoption or supporter card. No photos leave the user's device.
- **03 Validation & Cost:** Documents out-of-fold benchmarks, location/contact leakage cleanup, an honest negative result on 12-flag Pawpularity metadata, and a `$500` to `$5,000` fundraising allocation simulation.

## Repository Layout
```
app/                        Static web app (HTML/CSS/JS + exported JSON models + sample photos)
notebook/pawlift_studio.ipynb  Reproducible Kaggle notebook (EDA, 5-fold CV, plots, JSON export)
notebook/train_and_export.py   Standalone training & export script
docs/KAGGLE_WRITEUP_DRAFT.md   Draft hackathon writeup
assets/pawlift_demo_final.mp4  Walkthrough demo video (01:31)
```

## Run Locally
```bash
python -m http.server 8000 --directory app
```
Then open `http://localhost:8000`.

## Reproducible ML Pipeline
- Public Kaggle Notebook: https://www.kaggle.com/code/khamalputra/pawlift-studio
- Local script: `python notebook/train_and_export.py` (uses the official `petfinder-adoption-prediction` and `petfinder-pawpularity-score` CSVs inside `data/`).

## Deploy on Vercel
Import this repository in Vercel with:
- **Framework Preset:** `Other`
- **Build Command:** *(leave empty)*
- **Output Directory:** `app`

Zero environment variables or API keys are required.
