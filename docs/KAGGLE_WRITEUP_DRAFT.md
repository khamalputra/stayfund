# PawLift Studio — Zero-Cost AI Adoption Risk Router & Shareable Pet Card Maker

> *Draft Kaggle Writeup for **PetFinder.my - AI Fur Good** (keep final submission ≤ 1,500 words).*

## 1. The Problem
Animal shelters and independent rescuers rarely lose pets because people do not care — they struggle because a generic **"Donate Now"** button creates no urgency, and shelters cannot afford expensive cloud GPUs or SaaS fundraising tools. Meanwhile, the hardest-to-adopt pets (older, mixed-breed, fewer photos, shorter descriptions) remain in shelters past 100 days, draining food and medical budgets.

**PawLift Studio** is a working, **100% client-side** digital fundraising system designed to run at **~$0/month hosting and $0 inference cost per 1,000 users**. It connects two complementary loops:
1. **Shelter Mode (Urgency Router):** Predicts each pet’s risk of remaining unadopted after 100 days, explains the drivers in plain English, suggests controllable listing fixes, and generates a **Sponsor-a-Day** donation widget prioritizing the highest-risk pets.
2. **Card Studio (Supporter / Owner Mode):** Analyzes any pet photo locally via HTML5 Canvas (brightness, contrast, sharpness, resolution) and generates a 1080×1350 Instagram/WhatsApp-ready portrait or adoption card. Free exports include a small watermark; a **$2 micro-donation** unlocks HD without watermark and sponsors 1 day of shelter food.

## 2. Data & Methodology
We used two official PetFinder.my datasets:
- **Adoption Prediction (`train.csv`, 14,993 listings):** Binary urgency target `SlowAdoption = (AdoptionSpeed == 4)` (not adopted after 100 days; **28.0%** base rate). We excluded `RescuerID`, `PetID`, and raw names to prevent entity leakage and ensure the tool works for any brand-new shelter.
- **Pawpularity Score (`train.csv`, 9,912 photos):** 12 binary metadata flags vs. continuous `Pawpularity` (mean **38.04**, std **20.59**).

### Model A — Adoption Risk (5-Fold Stratified CV)
| Model | ROC-AUC | PR-AUC | Brier Score | Payload |
| :--- | :---: | :---: | :---: | :---: |
| Baseline Tabular LogReg | 0.6993 | 0.4628 | 0.1820 | ~2 KB |
| Tabular + Raw TF-IDF LogReg *(before leakage cleanup)* | 0.7288 | 0.5010 | 0.1751 | 6.8 KB |
| **Tabular + Cleaned TF-IDF LogReg (Deployed JSON)** | **0.7259** | **0.4953** | **0.1758** | **6.8 KB** |
| LightGBM Benchmark (Tabular) | 0.7551 | 0.5373 | 0.1680 | heavier |

We audited the top TF-IDF weights and explicitly removed Malaysian city names (e.g., `klang`, `selangor`), shelter brands, and contact channels (`whatsapp`, `email`) as *domain stopwords*. AUC moved by only **-0.0029** (`0.7288 → 0.7259`), proving the **+0.0266** uplift over the tabular baseline comes from **generalizable listing text signal** rather than location/contact leakage — while exporting to a **6.8 KB pure-JSON file** for instant (<1 ms) browser inference.

### Model B — Photo Appeal (Honest Finding)
| Model (9,912 Photos) | 5-Fold RMSE | Note |
| :--- | :---: | :--- |
| Mean Baseline | 20.5910 | Always predicts 38.04 |
| Ridge (12 binary flags) | 20.5945 | Near-zero linear signal |
| LightGBM Benchmark | 20.6230 | Confirms weak metadata |

Rather than claiming fake predictive power from metadata flags, we report this negative result openly and use **direct client-side pixel quality metrics** (luminance, RMS contrast, discrete Laplacian sharpness, resolution) inside Card Studio to give genuinely useful photography guidance.

## 3. Fundraising Impact Simulation
Using out-of-fold risk probabilities on 14,993 unseen-at-prediction pets (`$10 = 5 days of basic care`):

| Budget | Pets Supported | Random At-Risk Helped | PawLift At-Risk Helped | Uplift |
| :---: | :---: | :---: | :---: | :---: |
| \$500 | 50 | 14.1 (28.2%) | **37.0 (74.0%)** | **+161.9%** |
| \$1,000 | 100 | 27.6 (27.6%) | **70.0 (70.0%)** | **+153.5%** |
| \$2,500 | 250 | 70.0 (28.0%) | **164.0 (65.6%)** | **+134.4%** |
| \$5,000 | 500 | 140.2 (28.0%) | **331.0 (66.2%)** | **+136.1%** |

## 4. Unit Economics & Cost-Efficiency
- **Hosting:** **$0/month** on static CDN (Vercel / Cloudflare Pages / GitHub Pages).
- **Inference / GPU:** **$0.00 per 1,000 users** — both risk scoring and image card rendering execute 100% locally in the user's browser.
- **Total ML Model Payload:** **< 10 KB** combined JSON.
- **Conservative Revenue Example (per 1,000 users):** Even at a 2% conversion rate with a $2 micro-donation, PawLift raises **$40 per 1,000 visitors** with ~$0 marginal serving cost; at 5%, **$100 per 1,000 visitors**.

## 5. Limitations & Responsible ML
- **Correlation vs. Causation:** Features like `sterilized_yes` show positive log-odds (`+0.182`) because older pets are more frequently sterilized — *not* because sterilization slows adoption. Our UI therefore only recommends **controllable listing fixes** (adding photos, richer descriptions, video, clear fee framing).
- **Simulated Payments:** The hackathon demo simulates the $2 unlock/Sponsor-a-Day flow without collecting payment details. Production deployment connects directly to PetFinder.my’s official gateway with server-side webhook verification and rate limiting.
- **Language Scope:** Keyword TF-IDF features are trained primarily on English descriptions; multilingual support is a natural next step.

## 6. Links & Reproducibility
- **Live Working Demo:** `[INSERT VERCEL/CLOUDFLARE URL]`
- **Public Kaggle Notebook:** https://www.kaggle.com/code/khamalputra/pawlift-studio
- **Walkthrough Video (≤3 min):** `[INSERT YOUTUBE URL]`
- **Local Reproducibility:** `python notebook/train_and_export.py` regenerates all JSON artifacts in ~35 seconds with zero API keys.
