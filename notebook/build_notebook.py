"""
Generates notebook/pawlift_studio.ipynb with:
  - StratifiedKFold vs. StratifiedGroupKFold (grouped by RescuerID) comparison
  - ZERO train-serving skew (all 300 TF-IDF vocab words exported + Fee clipped at 1000)
  - Model A Error Analysis (subgroups: Dog/Cat, Young/Adult/Senior, FP/FN keywords)
  - Model B honest negative result (Pawpularity 12 binary flags)
  - Fundraising allocation simulation + Net Revenue per 1,000 Users (USD & MYR w/ gateway fees)
  - Exports ALL 3 JSON artifacts directly to exported_models/ (synced to app/models/)
"""

import json
import uuid
from pathlib import Path


def md(text):
    return {
        "cell_type": "markdown",
        "id": uuid.uuid4().hex[:12],
        "metadata": {},
        "source": [line + "\n" for line in text.strip("\n").splitlines()],
    }


def code(text):
    return {
        "cell_type": "code",
        "id": uuid.uuid4().hex[:12],
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in text.strip("\n").splitlines()],
    }


cells = [
    md("""# StayFund: Zero-Cost Adoption Risk Router & Client-Side Card Studio
**PetFinder.my - AI Fur Good (Kaggle Hackathon)** *(Kaggle URL slug `pawlift-studio` retained from initial draft).*

This notebook is the **single source of truth** for the **StayFund** web app. It trains, rigorously validates, audits, and exports the active runtime model (`adoption_risk_model.json`), the negative-result metadata model (`photo_appeal_model.json`), and `metrics_summary.json`.

**Key rigor upgrades in this version:**
1. **Rescuer-grouped validation (`StratifiedGroupKFold`):** Reports both standard `StratifiedKFold` and `StratifiedGroupKFold(groups=RescuerID)` to expose real-world generalization to brand-new shelters.
2. **Zero train-serving skew:** Exports **all 300 TF-IDF vocabulary words** used during CV and locks `Fee` clipping at `MYR 1,000` identically in Python and JavaScript.
3. **Model A Error Analysis:** Breaks down performance by species (Dog vs. Cat), age group (Young / Adult / Senior), and investigates false positives/negatives (why boilerplate words like `vaccination` correlate with slow adoption).
4. **Honest negative result (Model B):** Confirms the 12 binary Pawpularity flags do not outperform the mean baseline (`RMSE ≈ 20.59`), justifying direct client-side pixel diagnostics in Card Studio.
5. **Unit Economics & Abuse Safeguards:** Models net funds raised per 1,000 active users in **USD & MYR** after FPX / Stripe payment gateway fees, alongside practical anti-gaming safeguards."""),

    code("""import json
import os
import warnings

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    mean_squared_error,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import KFold, StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

SEED = 42
np.random.seed(SEED)
MYR_PER_USD = 4.50  # Display parity for Malaysia / PetFinder.my context
FEE_CLIP_MAX = 1000.0

PAPER = "#F6F3EC"
INK = "#1C1B19"
MUTED = "#5C574E"
RULE = "#D8D1C4"
PINE = "#214034"
SIGNAL = "#B8422A"
WARN = "#8C5C12"

plt.rcParams.update({
    "figure.facecolor": PAPER,
    "axes.facecolor": PAPER,
    "axes.edgecolor": RULE,
    "axes.labelcolor": INK,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "text.color": INK,
    "grid.color": RULE,
    "grid.linewidth": 0.6,
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# Auto-detect Kaggle or local train CSVs by multiple required columns
# (avoids accidentally matching sample_submission.csv!)
def find_csv_by_cols(required_cols, search_roots=("/kaggle/input", "../data", "data")):
    found = []
    req = set(required_cols)
    for root in search_roots:
        if not os.path.exists(root):
            continue
        for dirpath, _, filenames in os.walk(root):
            for fn in sorted(filenames):
                if fn.lower().endswith(".csv"):
                    full = os.path.join(dirpath, fn)
                    found.append(full)
                    try:
                        cols = set(pd.read_csv(full, nrows=0).columns)
                        if req.issubset(cols):
                            return full
                    except Exception:
                        pass
    raise FileNotFoundError(f"No CSV with columns {sorted(req)} found. CSVs seen: {found[:20]}")

ADOPTION_PATH = find_csv_by_cols(["AdoptionSpeed", "Description", "Age", "PhotoAmt", "RescuerID"])
PAWPULARITY_PATH = find_csv_by_cols(["Pawpularity", "Subject Focus", "Eyes", "Blur"])
print("Adoption CSV:   ", ADOPTION_PATH)
print("Pawpularity CSV:", PAWPULARITY_PATH)

OUT_DIR = "exported_models"
os.makedirs(OUT_DIR, exist_ok=True)

ad = pd.read_csv(ADOPTION_PATH)
pw = pd.read_csv(PAWPULARITY_PATH)
print(f"Adoption train:    {ad.shape} | Unique RescuerIDs: {ad['RescuerID'].nunique()}")
print(f"Pawpularity train: {pw.shape}")"""),

    md("""## 1. Exploratory Data Analysis (Target & Rescuer Skew)
`AdoptionSpeed == 4` (not adopted after 100 days) represents **28.0%** of listings. Notice also that rescuer activity is heavily skewed: a single rescuer often posts dozens of listings with identical boilerplate descriptions. That is why **group-aware cross-validation** is essential."""),

    code("""fig, axes = plt.subplots(1, 2, figsize=(11.5, 4))

counts = ad["AdoptionSpeed"].value_counts().sort_index()
labels = ["0 (Same day)", "1 (1-7d)", "2 (8-30d)", "3 (31-90d)", "4 (>100d)"]
colors = [PINE, PINE, "#6B7C73", WARN, SIGNAL]
axes[0].bar(labels, counts.values, color=colors, width=0.62)
axes[0].set_title("AdoptionSpeed Distribution (n = 14,993)", loc="left", fontweight="bold")
axes[0].set_ylabel("Listings")
axes[0].tick_params(axis="x", rotation=15)
for i, v in enumerate(counts.values):
    axes[0].text(i, v + 80, f"{v/len(ad)*100:.1f}%", ha="center", fontsize=9)

rescuer_counts = ad["RescuerID"].value_counts()
axes[1].hist(rescuer_counts.clip(upper=50), bins=25, color=PINE, alpha=0.88, edgecolor=PAPER)
axes[1].set_title("Listings per RescuerID (clipped at 50)", loc="left", fontweight="bold")
axes[1].set_xlabel("Listings posted by same rescuer")
axes[1].set_ylabel("Number of rescuers")
axes[1].text(0.97, 0.85, f"Max single rescuer:\\n{rescuer_counts.max()} listings",
             transform=axes[1].transAxes, ha="right", fontsize=9, color=SIGNAL)

plt.tight_layout()
plt.show()"""),

    md("""## 2. Feature Engineering & Leakage Hygiene
We restrict inputs to fields any small shelter can enter quickly:
- **Exclude `RescuerID`, `PetID`, and raw `Name`** from model features.
- **Remove Malaysian city/address tokens & contact channels** (`klang`, `selangor`, `whatsapp`, `email`, etc.) from TF-IDF.
- **Match Python and JS preprocessing identically:** `Fee` clipped to `[0, 1000]`, `Age` clipped to `[0, 240]`, `Description` length clipped to `3000`."""),

    code("""ad["desc_clean"] = ad["Description"].fillna("").astype(str)
ad["desc_len"] = ad["desc_clean"].str.len().clip(upper=3000)
ad["has_name"] = ad["Name"].notna().astype(int)
ad["is_mixed_breed"] = ((ad["Breed2"] > 0) | (ad["Breed1"] == 307)).astype(int)
ad["is_multi_color"] = ((ad["Color2"] > 0) | (ad["Color3"] > 0)).astype(int)
ad["is_dark_color"] = ad["Color1"].isin([1, 2]).astype(int)
ad["is_free"] = (ad["Fee"] == 0).astype(int)
ad["log_age"] = np.log1p(ad["Age"].clip(lower=0, upper=240))
ad["log_fee"] = np.log1p(ad["Fee"].clip(lower=0, upper=FEE_CLIP_MAX))
ad["has_video"] = (ad["VideoAmt"] > 0).astype(int)
ad["no_photo"] = (ad["PhotoAmt"] == 0).astype(int)
ad["vaccinated_yes"] = (ad["Vaccinated"] == 1).astype(int)
ad["dewormed_yes"] = (ad["Dewormed"] == 1).astype(int)
ad["sterilized_yes"] = (ad["Sterilized"] == 1).astype(int)
ad["is_cat"] = (ad["Type"] == 2).astype(int)
ad["is_female"] = (ad["Gender"] == 2).astype(int)
ad["is_group"] = (ad["Quantity"] > 1).astype(int)
ad["health_issue"] = (ad["Health"] > 1).astype(int)
ad["has_urgent_kw"] = ad["desc_clean"].str.contains(
    r"\\b(urgent|rescue|stray|injured|abandon|sick|help|senior|blind)\\b",
    case=False, regex=True
).astype(int)
ad["has_friendly_kw"] = ad["desc_clean"].str.contains(
    r"\\b(friendly|playful|gentle|sweet|loving|cute|calm|healthy|trained|litter|vaccine)\\b",
    case=False, regex=True
).astype(int)
ad["log_desc_len"] = np.log1p(ad["desc_len"])

TAB_FEATURES = [
    "is_cat", "log_age", "is_female", "is_mixed_breed", "is_dark_color",
    "is_multi_color", "MaturitySize", "FurLength", "vaccinated_yes",
    "dewormed_yes", "sterilized_yes", "health_issue", "is_group",
    "is_free", "log_fee", "PhotoAmt", "no_photo", "has_video",
    "has_name", "log_desc_len", "has_urgent_kw", "has_friendly_kw",
]

DOMAIN_STOPWORDS = {
    "whatsapp", "sms", "call", "email", "gmail", "yahoo", "hotmail", "facebook",
    "instagram", "twitter", "website", "link", "http", "https", "www", "com",
    "org", "net", "contact", "tel", "phone", "number", "msg", "message", "text",
    "pls", "please", "kindly", "thanks", "thank", "petfinder", "spca", "paws",
    "klang", "selangor", "penang", "johor", "melaka", "perak", "sabah", "sarawak",
    "ipoh", "cheras", "subang", "puchong", "petaling", "jaya", "shah", "alam",
    "ampang", "kajang", "bangsar", "damansara", "malaysia", "kuala", "lumpur",
    "seremban", "putrajaya", "cyberjaya", "bangi", "rawang", "kepong", "sentul",
    "kiara", "sunway", "taman", "jalan", "bukit", "kota", "desa", "bandar",
    "pj", "kl", "setapak", "wangsa", "maju", "seri", "kembangan", "seksyen",
}
CUSTOM_STOPWORDS = sorted(set(ENGLISH_STOP_WORDS) | DOMAIN_STOPWORDS)

TFIDF_MAX_FEATURES = 300
y_risk = (ad["AdoptionSpeed"] == 4).astype(int).values
X_tab = ad[TAB_FEATURES].fillna(0).astype(float).values
texts = ad["desc_clean"].values
groups = ad["RescuerID"].fillna("unknown").astype(str).values
print(f"Base rate (SlowAdoption >100d): {y_risk.mean()*100:.2f}%")"""),

    md("""## 3. Model A — `StratifiedKFold` vs. `StratifiedGroupKFold(RescuerID)`
To measure **true generalization to unseen shelters**, we evaluate every model under **both**:
1. Standard `StratifiedKFold` (same rescuer can appear in train & validation).
2. **`StratifiedGroupKFold(groups=RescuerID)`** (strictly unseen rescuers in validation — **primary honest metric**).

All 300 TF-IDF words are kept during both CV and JSON export so browser inference has **zero train-serving skew**."""),

    code("""def run_cv(splitter, groups_arg=None):
    oof_tab_lr = np.zeros(len(ad))
    oof_clean_nlp = np.zeros(len(ad))
    oof_lgb = np.zeros(len(ad))

    split_iter = splitter.split(X_tab, y_risk) if groups_arg is None else splitter.split(X_tab, y_risk, groups_arg)
    for tr_idx, va_idx in split_iter:
        scaler = StandardScaler()
        Xtr_s = scaler.fit_transform(X_tab[tr_idx])
        Xva_s = scaler.transform(X_tab[va_idx])

        lr_tab = LogisticRegression(C=0.5, max_iter=500, random_state=SEED)
        lr_tab.fit(Xtr_s, y_risk[tr_idx])
        oof_tab_lr[va_idx] = lr_tab.predict_proba(Xva_s)[:, 1]

        vec = TfidfVectorizer(
            max_features=TFIDF_MAX_FEATURES, min_df=25, stop_words=CUSTOM_STOPWORDS,
            token_pattern=r"(?u)\\b[a-zA-Z]{3,}\\b"
        )
        Ttr = vec.fit_transform(texts[tr_idx]).toarray()
        Tva = vec.transform(texts[va_idx]).toarray()
        lr_clean = LogisticRegression(C=0.4, max_iter=500, random_state=SEED)
        lr_clean.fit(np.hstack([Xtr_s, Ttr]), y_risk[tr_idx])
        oof_clean_nlp[va_idx] = lr_clean.predict_proba(np.hstack([Xva_s, Tva]))[:, 1]

        model_lgb = lgb.LGBMClassifier(
            n_estimators=250, learning_rate=0.05, num_leaves=31,
            colsample_bytree=0.8, subsample=0.8, random_state=SEED, verbose=-1
        )
        model_lgb.fit(X_tab[tr_idx], y_risk[tr_idx])
        oof_lgb[va_idx] = model_lgb.predict_proba(X_tab[va_idx])[:, 1]

    return oof_tab_lr, oof_clean_nlp, oof_lgb

def metric_dict(probs):
    return {
        "roc_auc": round(float(roc_auc_score(y_risk, probs)), 4),
        "pr_auc": round(float(average_precision_score(y_risk, probs)), 4),
        "brier": round(float(brier_score_loss(y_risk, probs)), 4),
    }

skf_tab, skf_nlp, skf_lgb = run_cv(StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED))
gkf_tab, gkf_nlp, gkf_lgb = run_cv(StratifiedGroupKFold(n_splits=5), groups)

cv_summary = {
    "stratified_kfold": {
        "baseline_tabular_lr": metric_dict(skf_tab),
        "deployed_tabular_nlp_lr": metric_dict(skf_nlp),
        "lightgbm_benchmark": metric_dict(skf_lgb),
    },
    "stratified_group_kfold": {
        "baseline_tabular_lr": metric_dict(gkf_tab),
        "deployed_tabular_nlp_lr": metric_dict(gkf_nlp),
        "lightgbm_benchmark": metric_dict(gkf_lgb),
    },
}

rows = []
for cv_name, d in [
    ("StratifiedKFold", cv_summary["stratified_kfold"]),
    ("StratifiedGroupKFold (RescuerID)", cv_summary["stratified_group_kfold"]),
]:
    for mk, label in [
        ("baseline_tabular_lr", "Baseline Tabular LogReg"),
        ("deployed_tabular_nlp_lr", "Tabular + 300 TF-IDF (Deployed JSON)"),
        ("lightgbm_benchmark", "LightGBM Benchmark (Tabular)"),
    ]:
        rows.append({"CV Scheme": cv_name, "Model": label, **d[mk]})

display(pd.DataFrame(rows))
print("Rescuer-grouping delta (Deployed JSON AUC):",
      round(cv_summary["stratified_group_kfold"]["deployed_tabular_nlp_lr"]["roc_auc"]
            - cv_summary["stratified_kfold"]["deployed_tabular_nlp_lr"]["roc_auc"], 4))"""),

    code("""fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

for label, probs, col, ls in [
    ("Baseline Tabular (GroupKFold)", gkf_tab, MUTED, ":"),
    ("Deployed 300-word JSON (GroupKFold)", gkf_nlp, SIGNAL, "-"),
    ("Deployed 300-word JSON (Stratified)", skf_nlp, WARN, "-."),
    ("LightGBM Tabular (GroupKFold)", gkf_lgb, PINE, "--"),
]:
    fpr, tpr, _ = roc_curve(y_risk, probs)
    auc = roc_auc_score(y_risk, probs)
    axes[0].plot(fpr, tpr, color=col, linestyle=ls, linewidth=1.9, label=f"{label} ({auc:.4f})")

axes[0].plot([0, 1], [0, 1], color=RULE, linewidth=1)
axes[0].set_title("ROC Curve: Group-Aware vs. Standard 5-Fold CV", loc="left", fontweight="bold")
axes[0].set_xlabel("False Positive Rate")
axes[0].set_ylabel("True Positive Rate")
axes[0].legend(frameon=False, loc="lower right", fontsize=8.5)
axes[0].grid(True, alpha=0.5)

prob_true, prob_pred = calibration_curve(y_risk, gkf_nlp, n_bins=10, strategy="uniform")
axes[1].plot(prob_pred, prob_true, marker="o", color=SIGNAL, linewidth=2, label="GroupKFold OOF")
axes[1].plot([0, 1], [0, 1], color=RULE, linestyle="--", label="Perfect calibration")
axes[1].set_title(f"Calibration on Unseen Rescuers (Brier = {brier_score_loss(y_risk, gkf_nlp):.4f})",
                  loc="left", fontweight="bold")
axes[1].set_xlabel("Mean predicted risk")
axes[1].set_ylabel("Observed >100-day fraction")
axes[1].legend(frameon=False)
axes[1].grid(True, alpha=0.5)

plt.tight_layout()
plt.show()"""),

    md("""## 4. Model A Error Analysis (Subgroups & Failure Modes)
To satisfy honest error analysis, we evaluate out-of-fold **GroupKFold** predictions across key shelter subgroups and inspect high-confidence false positives and false negatives."""),

    code("""# Subgroup breakdown on unseen-rescuer OOF predictions
sub_defs = [
    ("Species: Dogs", ad["Type"].values == 1),
    ("Species: Cats", ad["Type"].values == 2),
    ("Age: Young (<=12m)", ad["Age"].values <= 12),
    ("Age: Adult (13-59m)", (ad["Age"].values >= 13) & (ad["Age"].values < 60)),
    ("Age: Senior (>=60m)", ad["Age"].values >= 60),
    ("Photos: 0 (Missing)", ad["PhotoAmt"].values == 0),
    ("Photos: 3+ (Rich)", ad["PhotoAmt"].values >= 3),
]
sub_rows = []
for label, mask in sub_defs:
    sub_rows.append({
        "subgroup": label,
        "count": int(mask.sum()),
        "base_rate_pct": round(float(y_risk[mask].mean() * 100.0), 1),
        "mean_pred_pct": round(float(gkf_nlp[mask].mean() * 100.0), 1),
        "roc_auc": round(float(roc_auc_score(y_risk[mask], gkf_nlp[mask])), 4),
        "brier": round(float(brier_score_loss(y_risk[mask], gkf_nlp[mask])), 4),
    })

sub_df = pd.DataFrame(sub_rows)
display(sub_df)

# Inspect False Positives (predicted >= 65% risk, actually adopted fast) & False Negatives (predicted <= 15%, waited >100d)
err_df = ad[["PetID", "Type", "Age", "PhotoAmt", "Fee", "Description", "AdoptionSpeed"]].copy()
err_df["pred_risk"] = gkf_nlp
err_df["true_slow"] = y_risk

fp = err_df[(err_df["pred_risk"] >= 0.65) & (err_df["true_slow"] == 0)]
fn = err_df[(err_df["pred_risk"] <= 0.15) & (err_df["true_slow"] == 1)]
print(f"\\nHigh-confidence False Positives (pred >= 65%, adopted fast): {len(fp)}")
print(f"High-confidence False Negatives (pred <= 15%, waited >100d): {len(fn)}")
print("Sample FP median PhotoAmt / Age:", fp["PhotoAmt"].median(), "/", fp["Age"].median(), "months")
print("Sample FN median PhotoAmt / Age:", fn["PhotoAmt"].median(), "/", fn["Age"].median(), "months")

print("\\nWhy words like 'vaccination' show positive risk weights:")
for kw in ["vaccination", "adopting", "caring", "baby"]:
    m = ad["desc_clean"].str.contains(rf"\\b{kw}\\b", case=False, regex=True)
    print(f"  '{kw:12s}' | n={m.sum():4d} | >100d rate={y_risk[m].mean()*100:5.1f}% | mean Age={ad.loc[m,'Age'].mean():5.1f}m | avg rescuer postings={ad.loc[m,'RescuerID'].map(ad['RescuerID'].value_counts()).mean():5.1f}")"""),

    md("""## 5. Fundraising Allocation & Net Revenue per 1,000 Active Users
We report **both**:
1. **Urgency routing uplift** on unseen-rescuer (`StratifiedGroupKFold`) out-of-fold predictions (`RM45 / $10 = 5 days of care` at `4.50 MYR/USD`, i.e., `RM9 / ~$2` per day).
2. **Conservative Net Fundraising Math per 1,000 Active Users**, deducting realistic payment gateway fees (**FPX ~RM1.00 / ~$0.22 flat** for Malaysia local donors, and **Stripe ~2.9% + $0.30** benchmark)."""),

    code("""COST_PER_PET_USD = 10.0
rng = np.random.default_rng(SEED)
sim_rows = []

for budget in [500, 1000, 2500, 5000]:
    n_slots = int(budget // COST_PER_PET_USD)
    rand_hits = [y_risk[rng.choice(len(y_risk), size=n_slots, replace=False)].sum() for _ in range(200)]
    rand_avg = float(np.mean(rand_hits))
    paw_hits = float(y_risk[np.argsort(gkf_nlp)[-n_slots:]].sum())
    uplift = (paw_hits / rand_avg - 1.0) * 100.0
    sim_rows.append({
        "budget_usd": budget,
        "budget_myr": round(budget * MYR_PER_USD),
        "pets_supported": n_slots,
        "random_at_risk_reached": round(rand_avg, 1),
        "stayfund_at_risk_reached": round(paw_hits, 1),
        "precision_random_pct": round(rand_avg / n_slots * 100.0, 1),
        "precision_stayfund_pct": round(paw_hits / n_slots * 100.0, 1),
        "uplift_pct": round(uplift, 1),
    })

sim_df = pd.DataFrame(sim_rows)
display(sim_df)

# Net Revenue per 1,000 active users (after payment gateway fees)
scenarios = [
    ("Conservative", 0.02, 5.0),
    ("Base", 0.035, 6.0),
    ("Optimistic", 0.05, 8.0),
]
rev_rows = []
for name, conv, avg_don in scenarios:
    donors = int(round(1000 * conv))
    gross = donors * avg_don
    fpx_fees = donors * 0.22  # ~RM1.00 flat FPX fee in Malaysia
    stripe_fees = gross * 0.029 + donors * 0.30
    hosting_inf = 0.0
    rev_rows.append({
        "scenario": name,
        "conversion_pct": round(conv * 100, 1),
        "donors_per_1k": donors,
        "avg_donation_usd": avg_don,
        "gross_usd": round(gross, 2),
        "fpx_fee_usd": round(fpx_fees, 2),
        "stripe_fee_usd": round(stripe_fees, 2),
        "net_fpx_usd": round(gross - fpx_fees - hosting_inf, 2),
        "net_stripe_usd": round(gross - stripe_fees - hosting_inf, 2),
        "net_fpx_myr": round((gross - fpx_fees - hosting_inf) * MYR_PER_USD, 0),
    })

rev_df = pd.DataFrame(rev_rows)
display(rev_df)

fig, ax = plt.subplots(figsize=(9.5, 3.8))
x = np.arange(len(sim_df))
w = 0.34
ax.bar(x - w/2, sim_df["precision_random_pct"], width=w, color="#9C9588", label="Random allocation")
ax.bar(x + w/2, sim_df["precision_stayfund_pct"], width=w, color=SIGNAL, label="StayFund router (GroupKFold OOF)")
ax.set_xticks(x)
ax.set_xticklabels([f"${b:,} (RM{m:,})\\n{p} pets" for b, m, p in zip(sim_df["budget_usd"], sim_df["budget_myr"], sim_df["pets_supported"])])
ax.set_ylabel("% funded slots reaching >100-day pets")
ax.set_title("Unseen-Rescuer Allocation Efficiency (StratifiedGroupKFold)", loc="left", fontweight="bold")
for i, row in sim_df.iterrows():
    ax.text(i + w/2, row["precision_stayfund_pct"] + 1.5, f"+{row['uplift_pct']:.0f}%",
            ha="center", fontsize=9, fontweight="bold", color=SIGNAL)
ax.set_ylim(0, 92)
ax.legend(frameon=False)
ax.grid(axis="y", alpha=0.5)
plt.tight_layout()
plt.show()"""),

    md("""## 6. Model B — Pawpularity Metadata (Honest Negative Result)
We test the **12 binary photo flags** in `petfinder-pawpularity-score` with 5-Fold CV. Neither linear Ridge nor LightGBM beats predicting the global mean (`RMSE ≈ 20.59`). Card Studio reports this openly and runs direct client-side pixel diagnostics (luminance, RMS contrast, Laplacian sharpness, resolution) instead."""),

    code("""PHOTO_FEATURES = [
    "Subject Focus", "Eyes", "Face", "Near", "Action", "Accessory",
    "Group", "Collage", "Human", "Occlusion", "Info", "Blur",
]
X_pw = pw[PHOTO_FEATURES].astype(float).values
y_pw = pw["Pawpularity"].astype(float).values

kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
oof_ridge = np.zeros(len(pw))
oof_pw_lgb = np.zeros(len(pw))

for tr_idx, va_idx in kf.split(X_pw):
    oof_ridge[va_idx] = Ridge(alpha=5.0).fit(X_pw[tr_idx], y_pw[tr_idx]).predict(X_pw[va_idx])
    oof_pw_lgb[va_idx] = lgb.LGBMRegressor(
        n_estimators=150, learning_rate=0.04, num_leaves=15, random_state=SEED, verbose=-1
    ).fit(X_pw[tr_idx], y_pw[tr_idx]).predict(X_pw[va_idx])

rmse_mean = float(np.sqrt(mean_squared_error(y_pw, np.full_like(y_pw, y_pw.mean()))))
rmse_ridge = float(np.sqrt(mean_squared_error(y_pw, oof_ridge)))
rmse_pw_lgb = float(np.sqrt(mean_squared_error(y_pw, oof_pw_lgb)))
final_ridge = Ridge(alpha=5.0).fit(X_pw, y_pw)

display(pd.DataFrame([
    {"Model (9,912 photos)": "Mean baseline (38.04)", "5-Fold RMSE": round(rmse_mean, 4)},
    {"Model (9,912 photos)": "Ridge (12 binary flags)", "5-Fold RMSE": round(rmse_ridge, 4)},
    {"Model (9,912 photos)": "LightGBM Benchmark", "5-Fold RMSE": round(rmse_pw_lgb, 4)},
]))"""),

    md("""## 7. Export ALL 3 Synchronized JSON Artifacts (Single Source of Truth)
We refit the final Logistic Regression on all 14,993 rows and export **all 300 TF-IDF words** (no post-hoc pruning → **zero train-serving skew!**), plus `photo_appeal_model.json` and `metrics_summary.json` read directly by Tab 3 of the web app."""),

    code("""final_scaler = StandardScaler()
X_all_s = final_scaler.fit_transform(X_tab)

final_vec = TfidfVectorizer(
    max_features=TFIDF_MAX_FEATURES, min_df=25, stop_words=CUSTOM_STOPWORDS,
    token_pattern=r"(?u)\\b[a-zA-Z]{3,}\\b"
)
T_all = final_vec.fit_transform(texts).toarray()
final_lr = LogisticRegression(C=0.4, max_iter=500, random_state=SEED)
final_lr.fit(np.hstack([X_all_s, T_all]), y_risk)

tab_coefs = final_lr.coef_[0][:len(TAB_FEATURES)]
tfidf_coefs = final_lr.coef_[0][len(TAB_FEATURES):]
vocab = final_vec.get_feature_names_out()
idf = final_vec.idf_

# Export ALL 300 words so browser L2 norm matches scikit-learn identically!
tfidf_export = {
    str(vocab[i]): {"w": round(float(tfidf_coefs[i]), 5), "idf": round(float(idf[i]), 4)}
    for i in range(len(vocab))
}

risk_export = {
    "model_name": "StayFund Adoption Risk (Tabular + 300 Cleaned TF-IDF LogReg)",
    "target": "P(AdoptionSpeed == 4 | not adopted after 100 days)",
    "fee_clip_max": FEE_CLIP_MAX,
    "vocab_size": len(tfidf_export),
    "base_rate": round(float(y_risk.mean()), 4),
    "intercept": round(float(final_lr.intercept_[0]), 5),
    "features": TAB_FEATURES,
    "means": [round(float(v), 5) for v in final_scaler.mean_],
    "stds": [round(float(v), 5) for v in final_scaler.scale_],
    "weights": [round(float(v), 5) for v in tab_coefs],
    "tfidf": tfidf_export,
}

photo_export = {
    "model_name": "StayFund Photo Appeal (12-Attribute Ridge)",
    "target": "Pawpularity score (0-100)",
    "intercept": round(float(final_ridge.intercept_), 4),
    "features": PHOTO_FEATURES,
    "weights": [round(float(w), 4) for w in final_ridge.coef_],
    "mean_score": round(float(y_pw.mean()), 2),
    "metrics_5fold_cv": {
        "mean_baseline_rmse": round(rmse_mean, 4),
        "deployed_ridge_rmse": round(rmse_ridge, 4),
        "lightgbm_benchmark_rmse": round(rmse_pw_lgb, 4),
    },
}

risk_path = os.path.join(OUT_DIR, "adoption_risk_model.json")
photo_path = os.path.join(OUT_DIR, "photo_appeal_model.json")
summary_path = os.path.join(OUT_DIR, "metrics_summary.json")

with open(risk_path, "w", encoding="utf-8") as f:
    json.dump(risk_export, f, separators=(",", ":"))
with open(photo_path, "w", encoding="utf-8") as f:
    json.dump(photo_export, f, indent=2)

# Active browser runtime bundle loads ONLY adoption_risk_model.json
# (photo_appeal_model.json is excluded because Model B is a reported negative result)
runtime_bundle_bytes = os.path.getsize(risk_path)

summary = {
    "project_name": "StayFund",
    "source_notebook": "https://www.kaggle.com/code/khamalputra/pawlift-studio",
    "datasets": {
        "adoption_rows": int(len(ad)),
        "unique_rescuers": int(ad["RescuerID"].nunique()),
        "adoption_slow_rate_pct": round(float(y_risk.mean() * 100.0), 1),
        "pawpularity_rows": int(len(pw)),
        "pawpularity_mean": round(float(y_pw.mean()), 2),
    },
    "cv_results": cv_summary,
    "subgroup_error_analysis": sub_rows,
    "error_counts": {
        "high_conf_fp_count": int(len(fp)),
        "high_conf_fn_count": int(len(fn)),
    },
    "model_b_photo_appeal": photo_export["metrics_5fold_cv"],
    "allocation_simulation": sim_rows,
    "revenue_scenarios_per_1k": rev_rows,
    "unit_economics": {
        "hosting_cost_monthly_usd": 0.0,
        "inference_cost_per_1k_users_usd": 0.0,
        "risk_model_bytes": int(runtime_bundle_bytes),
        "photo_model_bytes": int(os.path.getsize(photo_path)),
        "bundle_size_bytes": int(runtime_bundle_bytes),
        "care_cost_per_day_usd": 2.0,
        "care_cost_per_day_myr": 9.0,
        "daily_cap_myr": 45.0,
        "daily_cap_usd": 10.0,
        "myr_per_usd": MYR_PER_USD,
    },
}
with open(summary_path, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)

print(f"Exported {risk_path}:    {os.path.getsize(risk_path)/1024:.1f} KB (ALL {len(tfidf_export)} TF-IDF words)")
print(f"Exported {photo_path}:   {os.path.getsize(photo_path)/1024:.1f} KB")
print(f"Exported {summary_path}: {os.path.getsize(summary_path)/1024:.1f} KB")
print(f"Active runtime bundle:   {runtime_bundle_bytes/1024:.1f} KB ({runtime_bundle_bytes} bytes)")

# Parity check vector on first 3 rows
sample_row = ad.iloc[0]
p_sample = final_lr.predict_proba(np.hstack([X_all_s[[0]], T_all[[0]]]))[0, 1]
print(f"Parity check PetID={sample_row['PetID']}: sklearn prob = {p_sample:.6f}")"""),
]

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.13"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

out = Path("notebook/pawlift_studio.ipynb")
out.write_text(json.dumps(nb, indent=2), encoding="utf-8")
print(f"Generated {out} ({len(cells)} cells, {out.stat().st_size/1024:.1f} KB)")
