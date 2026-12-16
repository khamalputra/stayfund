# StayFund: Zero-Cost Adoption Risk Router, Free Shelter Posters & Donor Sponsorship Queue

> **Kaggle Writeup for PetFinder.my - AI Fur Good** *(under 1,500 words).*

## 1. Problem & User Roles
Small animal shelters and independent rescuers rarely struggle because people do not care. They struggle because generic **"Donate Now"** buttons fail to create urgency around pets stuck past 100 days, and paid cloud AI services cost more than grassroots rescues can afford.

**StayFund** runs **100% client-side** at **$0/month hosting and $0.00 inference cost per 1,000 active users**, with clear separation between the two sides of fundraising:
1. **Shelters & Rescuers (100% Free, No Watermarks):** Use **01 Shelter Intake** to estimate >100-day wait risk, review plain-language drivers and controllable listing fixes, and export **free clean HD adoption posters** (`1080×1350` PNG) with a PetFinder.my link and QR placeholder.
2. **Donors & Pet Owners (Funding Engine):** Browse the **Urgent Care Queue** (verified `PetID` listings sorted by risk, capped at **RM45 / ~$10 per pet per day**) to sponsor meals (**RM9 / ~$2 = 1 day of care** at `4.50 MYR/USD`), or earn an optional **Supporter Certificate** with a demo receipt ID.

## 2. Data, Validation & Error Analysis
We trained on two official PetFinder.my datasets and kept our [public Kaggle Notebook](https://www.kaggle.com/code/khamalputra/stayfund) as the single source of truth exporting all three JSON files (`adoption_risk_model.json`, `photo_appeal_model.json`, `metrics_summary.json`) read directly by the web app.

### Model A — Adoption Risk (`14,993` listings, `28.0%` >100-day base rate)
We excluded `RescuerID`, `PetID`, and raw names from model features, and stripped Malaysian city/address tokens (`klang`, `selangor`) and contact channels (`whatsapp`, `email`) from TF-IDF. To eliminate **train-serving skew**, we exported **all 300 TF-IDF vocabulary words** used in CV (`11.5 KB` JSON) and clipped `Fee` at `MYR 1,000` identically in Python and JavaScript.

Crucially, we evaluated under **both** standard `StratifiedKFold` and **`StratifiedGroupKFold(n_splits=5, groups=RescuerID)`** to measure true generalization to unseen shelters:

| CV Scheme | Model | ROC-AUC | PR-AUC | Brier |
| :--- | :--- | :---: | :---: | :---: |
| StratifiedKFold | Baseline tabular LogReg | 0.6993 | 0.4628 | 0.1820 |
| StratifiedKFold | Tabular + 300 cleaned TF-IDF | 0.7259 | 0.4953 | 0.1758 |
| StratifiedKFold | LightGBM benchmark (tabular) | 0.7547 | 0.5355 | 0.1681 |
| GroupKFold (`RescuerID`) | Baseline tabular LogReg | 0.6959 | 0.4591 | 0.1826 |
| **GroupKFold (`RescuerID`)** | **Tabular + 300 cleaned TF-IDF (Deployed)** | **0.7080** | **0.4738** | **0.1801** |
| GroupKFold (`RescuerID`) | LightGBM benchmark (tabular) | 0.7306 | 0.4887 | 0.1755 |

Grouping by `RescuerID` drops the deployed model by `-0.0179` AUC (and LightGBM by `-0.0241`), confirming that rescuer-specific boilerplate descriptions inflate naive CV scores.

### Subgroup Error Analysis (`StratifiedGroupKFold` OOF)
- **Dogs (`n=8,132`):** `29.7%` actual vs `30.2%` pred (`AUC 0.7145`).
- **Cats (`n=6,861`):** `26.0%` actual vs `26.1%` pred (`AUC 0.6958`).
- **Young ≤12m (`n=12,211`):** `25.3%` actual vs `24.9%` pred (`AUC 0.7040`).
- **Adult 13–59m (`n=2,191`):** `42.2%` actual vs `42.6%` pred (`AUC 0.6618`).
- **Senior ≥60m (`n=591`):** `31.0%` actual vs `46.1%` pred (`AUC 0.6859`) — **over-predicted** because `log_age` extrapolates linearly.
- **Missing photo (`n=341`):** `62.5%` actual vs `62.6%` pred (`AUC 0.5920`).
- **Rich photos 3+ (`n=9,059`):** `24.5%` actual vs `25.3%` pred (`AUC 0.7134`).
- High-confidence errors: **193 false positives** (pred ≥65%, adopted fast) and **370 false negatives** (pred ≤15%, waited >100d).
- Words like `vaccination` carry positive risk weights not because vaccination slows adoptions, but because high-volume shelters reuse standardized medical boilerplate on slower-moving rescues. Similarly, `sterilized_yes` correlates with older age, so the UI flags it as an age proxy and never advises skipping sterilization.

### Model B — Photo Metadata (`9,912` Pawpularity photos, Negative Result)
Using 5-Fold CV, the 12 binary metadata flags do not beat predicting the global mean (`38.04`): Mean baseline `RMSE 20.5910`, Ridge `20.5945`, LightGBM `20.6230`. Rather than masking this weak signal, **Card Studio** measures **direct client-side pixel quality** (brightness, RMS contrast, Laplacian sharpness, resolution) on HTML5 Canvas.

## 3. Fundraising Impact & Net Unit Economics (per 1,000 Active Users)
### Allocation Uplift (`StratifiedGroupKFold` OOF, `RM45 / $10 = 5 care days`)
| Budget | Random At-Risk Helped | StayFund Router | Uplift |
| :--- | :---: | :---: | :---: |
| \$500 (RM2,250 · 50 pets) | 14.1 (28.2%) | **36.0 (72.0%)** | **+154.9%** |
| \$1,000 (RM4,500 · 100 pets) | 27.6 (27.6%) | **68.0 (68.0%)** | **+146.2%** |
| \$2,500 (RM11,250 · 250 pets) | 70.0 (28.0%) | **165.0 (66.0%)** | **+135.8%** |
| \$5,000 (RM22,500 · 500 pets) | 140.2 (28.0%) | **314.0 (62.8%)** | **+123.9%** |

### Net Funds Raised per 1,000 Active Users (After Gateway Fees)
- **Hosting & ML Inference:** **`$0.00 / 1,000 users`** (static CDN, **`11.5 KB`** active runtime ML model).
- **Conservative (2.0% × $5 = $100 gross):** Net **$95.60 (RM430)** via FPX (~RM1 flat) · **$91.10** via Stripe (2.9% + $0.30).
- **Base (3.5% × $6 = $210 gross):** Net **$202.30 (RM910)** via FPX · **$193.41** via Stripe.
- **Optimistic (5.0% × $8 = $400 gross):** Net **$389.00 (RM1,750)** via FPX · **$373.40** via Stripe.

*(Displayed MYR equivalents use `4.50 MYR/USD`.)*

## 4. Practical Abuse & Bot Safeguards
1. **Daily Sponsorship Cap (RM45 / ~$10 per pet):** Limits concentration if a single listing is gamed.
2. **Verified `PetID` Payout Gate:** Donor funds route only to verified PetFinder.my shelter listings, never arbitrary user forms.
3. **Anti-Gaming Anomaly Flag:** Detects keyword stuffing (≥4 urgency terms) and missing-photo listings in the UI, holding them for review before automated donor queue placement.
4. **Server-Side Receipt Verification:** The demo simulates payments locally with `SF-DEMO-XXXX` receipt IDs; production certificates are issued by a signed payment gateway webhook (FPX / Stripe), never a client-side toggle.

## 5. Limitations & Links
- **Simulated Payments:** No real money is collected in this hackathon demo.
- **Language Scope:** TF-IDF keywords are primarily English; Bahasa Melayu / Chinese tokenization is a logical next step for Malaysia.
- **Public Kaggle Notebook:** https://www.kaggle.com/code/khamalputra/stayfund
- **GitHub Repository:** https://github.com/khamalputra/stayfund
- **Live Working Demo:** https://stayfund.vercel.app/
- **Walkthrough Video (≤3 min):** https://www.youtube.com/watch?v=e1QLqtJ-UTU
