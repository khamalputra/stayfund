# StayFund

A zero-cost, browser-based adoption urgency router, free shelter poster maker, and donor sponsorship queue built for the **PetFinder.my - AI Fur Good** Kaggle hackathon.

Everything runs client-side with static hosting (`$0/month` hosting, `$0.00` inference cost per 1,000 users, and **11.5 KB** active runtime ML JSON payload — including all **300** TF-IDF vocabulary words with zero train-serving skew).

## How Roles Work
- **01 Shelter Intake (100% Free, No Watermarks):** Predicts each pet's >100-day wait risk (`StratifiedGroupKFold` per `RescuerID`: `ROC-AUC 0.7080`; `StratifiedKFold`: `0.7259`), flags keyword-stuffing or missing-photo anomalies, explains top drivers, and hands off to the free HD poster generator.
- **02 Card Studio & Donor Queue:**
  - *Shelter Adoption Poster:* Always **100% free HD (`1080×1350`)**, zero watermark, realistic PetFinder.my footer + QR placeholder.
  - *Urgent Care Queue (Donor View):* Verified `PetID` listings sorted by risk with a **RM45 (~$10)/pet daily cap** and live demo sponsorship totals.
  - *Optional Supporter Certificate:* **RM9 (~$2)** simulated micro-donation issues a demo receipt ID (`SF-DEMO-XXXX`).
- **03 Validation & Economics:** Loaded **100% dynamically** from `app/models/metrics_summary.json` (exported directly by `notebook/stayfund_studio.ipynb`), displaying rescuer-grouped CV, subgroup error analysis, Model B's honest negative result, net revenue per 1,000 active users (after FPX / Stripe fees), and abuse safeguards.

## Run Locally
```bash
python -m http.server 8000 --directory app
```
Then open `http://localhost:8000`.

## Reproducible Links
- **Live Web App:** https://stayfund.vercel.app/
- **Demo Video (2:44):** https://www.youtube.com/watch?v=e1QLqtJ-UTU
- **Public Kaggle Notebook:** https://www.kaggle.com/code/khamalputra/stayfund
- **Deploy on Vercel:** Import repo with **Framework Preset:** `Other`, **Build Command:** *(empty)*, **Output Directory:** `app` (configured in `vercel.json`).
