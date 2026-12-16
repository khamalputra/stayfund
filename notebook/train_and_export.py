"""
PawLift Studio - Reproducible ML Training & Client-Side Export Pipeline
Hackathon: PetFinder.my - AI Fur Good

Trains two lightweight, validated models on official PetFinder.my datasets:
  1. Model A (Adoption Risk): Predicts P(AdoptionSpeed == 4, i.e., not adopted >100 days)
     using shelter-fillable tabular features + TF-IDF NLP keywords from Description.
  2. Model B (Photo Appeal): Predicts Pawpularity score (0-100) from the 12 photo attributes
     to power actionable photography feedback inside the Card Studio.

Also runs a Fundraising Allocation Simulation (Random vs. PawLift Urgency Router)
and exports tiny pure-JSON artifacts (<100 KB total) for $0 client-side inference.
"""

import json
import os
import re
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    mean_squared_error,
    roc_auc_score,
)
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

os.makedirs("app/models", exist_ok=True)
os.makedirs("docs", exist_ok=True)

SEED = 42
np.random.seed(SEED)

# ---------------------------------------------------------------------------
# 1. MODEL A: ADOPTION RISK (PetFinder.my Adoption Prediction)
# ---------------------------------------------------------------------------
print("=== [1/3] Training Model A: Adoption Risk ===")
ad = pd.read_csv("data/adoption/train.csv")

# Exclude RescuerID / PetID / Name to prevent entity leakage and keep form simple.
ad["desc_clean"] = ad["Description"].fillna("").astype(str)
ad["desc_len"] = ad["desc_clean"].str.len().clip(upper=3000)
ad["desc_words"] = ad["desc_clean"].str.split().str.len().clip(upper=500)
ad["has_name"] = ad["Name"].notna().astype(int)
ad["is_mixed_breed"] = ((ad["Breed2"] > 0) | (ad["Breed1"] == 307)).astype(int)
ad["is_multi_color"] = ((ad["Color2"] > 0) | (ad["Color3"] > 0)).astype(int)
ad["is_dark_color"] = (ad["Color1"].isin([1, 2])).astype(int)  # Black / Brown
ad["is_free"] = (ad["Fee"] == 0).astype(int)
ad["log_age"] = np.log1p(ad["Age"].clip(lower=0, upper=240))
ad["log_fee"] = np.log1p(ad["Fee"].clip(lower=0, upper=1000))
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
    r"\b(urgent|rescue|stray|injured|abandon|sick|help|senior|blind)\b",
    case=False,
    regex=True,
).astype(int)
ad["has_friendly_kw"] = ad["desc_clean"].str.contains(
    r"\b(friendly|playful|gentle|sweet|loving|cute|calm|healthy|trained|litter|vaccine)\b",
    case=False,
    regex=True,
).astype(int)
ad["log_desc_len"] = np.log1p(ad["desc_len"])

TAB_FEATURES = [
    "is_cat",
    "log_age",
    "is_female",
    "is_mixed_breed",
    "is_dark_color",
    "is_multi_color",
    "MaturitySize",
    "FurLength",
    "vaccinated_yes",
    "dewormed_yes",
    "sterilized_yes",
    "health_issue",
    "is_group",
    "is_free",
    "log_fee",
    "PhotoAmt",
    "no_photo",
    "has_video",
    "has_name",
    "log_desc_len",
    "has_urgent_kw",
    "has_friendly_kw",
]

y_risk = (ad["AdoptionSpeed"] == 4).astype(int).values
X_tab = ad[TAB_FEATURES].fillna(0).astype(float).values
texts = ad["desc_clean"].values

# Remove location names, shelter brands, and contact-channel leakage so the model
# generalizes across shelters worldwide rather than memorizing city/era artifacts.
DOMAIN_STOPWORDS = {
    # Contact & platform channels
    "whatsapp", "sms", "call", "email", "gmail", "yahoo", "hotmail", "facebook",
    "instagram", "twitter", "website", "link", "http", "https", "www", "com",
    "org", "net", "contact", "tel", "phone", "number", "msg", "message", "text",
    "pls", "please", "kindly", "thanks", "thank", "petfinder", "spca", "paws",
    # Malaysian locations & common address tokens
    "klang", "selangor", "penang", "johor", "melaka", "perak", "sabah", "sarawak",
    "ipoh", "cheras", "subang", "puchong", "petaling", "jaya", "shah", "alam",
    "ampang", "kajang", "bangsar", "damansara", "malaysia", "kuala", "lumpur",
    "seremban", "putrajaya", "cyberjaya", "bangi", "rawang", "kepong", "sentul",
    "kiara", "sunway", "taman", "jalan", "bukit", "kota", "desa", "bandar",
    "pj", "kl", "setapak", "wangsa", "maju", "seri", "kembangan", "seksyen",
}
CUSTOM_STOPWORDS = sorted(set(ENGLISH_STOP_WORDS) | DOMAIN_STOPWORDS)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

oof_tab_lr = np.zeros(len(ad))
oof_nlp_lr = np.zeros(len(ad))
oof_lgb = np.zeros(len(ad))

for fold, (tr_idx, va_idx) in enumerate(skf.split(X_tab, y_risk)):
    # 1) Tabular-only Logistic Regression baseline
    scaler = StandardScaler()
    Xtr_s = scaler.fit_transform(X_tab[tr_idx])
    Xva_s = scaler.transform(X_tab[va_idx])
    lr_tab = LogisticRegression(C=0.5, max_iter=500, random_state=SEED)
    lr_tab.fit(Xtr_s, y_risk[tr_idx])
    oof_tab_lr[va_idx] = lr_tab.predict_proba(Xva_s)[:, 1]

    # 2) Tabular + TF-IDF Logistic Regression (deployable pure-JSON model!)
    vec = TfidfVectorizer(
        max_features=300,
        ngram_range=(1, 1),
        min_df=25,
        stop_words=CUSTOM_STOPWORDS,
        token_pattern=r"(?u)\b[a-zA-Z]{3,}\b",
    )
    Ttr = vec.fit_transform(texts[tr_idx]).toarray()
    Tva = vec.transform(texts[va_idx]).toarray()
    Xtr_full = np.hstack([Xtr_s, Ttr])
    Xva_full = np.hstack([Xva_s, Tva])
    lr_full = LogisticRegression(C=0.4, max_iter=500, random_state=SEED)
    lr_full.fit(Xtr_full, y_risk[tr_idx])
    oof_nlp_lr[va_idx] = lr_full.predict_proba(Xva_full)[:, 1]

    # 3) LightGBM Benchmark (Tabular + SVD-free engineered NLP)
    model_lgb = lgb.LGBMClassifier(
        n_estimators=250,
        learning_rate=0.05,
        num_leaves=31,
        subsample_for_bin=10000,
        colsample_bytree=0.8,
        subsample=0.8,
        random_state=SEED,
        verbose=-1,
    )
    model_lgb.fit(X_tab[tr_idx], y_risk[tr_idx])
    oof_lgb[va_idx] = model_lgb.predict_proba(X_tab[va_idx])[:, 1]


def eval_bin(name, probs):
    auc = roc_auc_score(y_risk, probs)
    ap = average_precision_score(y_risk, probs)
    brier = brier_score_loss(y_risk, probs)
    print(f"  {name:28s} | ROC-AUC={auc:.4f} | PR-AUC={ap:.4f} | Brier={brier:.4f}")
    return {"roc_auc": round(float(auc), 4), "pr_auc": round(float(ap), 4), "brier": round(float(brier), 4)}


m_tab_lr = eval_bin("Baseline Tabular LogReg", oof_tab_lr)
m_nlp_lr = eval_bin("Tabular+NLP LogReg (JSON)", oof_nlp_lr)
m_lgb = eval_bin("LightGBM Benchmark (Tab)", oof_lgb)

# Fit final deployable Tabular+NLP LogReg on all data
final_scaler = StandardScaler()
X_all_s = final_scaler.fit_transform(X_tab)
final_vec = TfidfVectorizer(
    max_features=300,
    ngram_range=(1, 1),
    min_df=25,
    stop_words=CUSTOM_STOPWORDS,
    token_pattern=r"(?u)\b[a-zA-Z]{3,}\b",
)
T_all = final_vec.fit_transform(texts).toarray()
X_all_full = np.hstack([X_all_s, T_all])
final_lr = LogisticRegression(C=0.4, max_iter=500, random_state=SEED)
final_lr.fit(X_all_full, y_risk)

tab_coefs = final_lr.coef_[0][: len(TAB_FEATURES)]
tfidf_coefs = final_lr.coef_[0][len(TAB_FEATURES) :]
vocab = final_vec.get_feature_names_out()
idf = final_vec.idf_

# Keep top 160 most informative words (80 risk + 80 protective) for ultra-tiny JSON
top_pos = np.argsort(tfidf_coefs)[-80:]
top_neg = np.argsort(tfidf_coefs)[:80]
keep_idx = sorted(set(top_pos.tolist() + top_neg.tolist()))

tfidf_export = {
    str(vocab[i]): {
        "w": round(float(tfidf_coefs[i]), 5),
        "idf": round(float(idf[i]), 4),
    }
    for i in keep_idx
}

risk_export = {
    "model_name": "PawLift Adoption Risk (Tabular + TF-IDF Logistic Regression)",
    "target": "P(AdoptionSpeed == 4 | not adopted after 100 days)",
    "base_rate": round(float(y_risk.mean()), 4),
    "intercept": round(float(final_lr.intercept_[0]), 5),
    "features": TAB_FEATURES,
    "means": [round(float(v), 5) for v in final_scaler.mean_],
    "stds": [round(float(v), 5) for v in final_scaler.scale_],
    "weights": [round(float(v), 5) for v in tab_coefs],
    "tfidf": tfidf_export,
    "metrics_5fold_cv": {
        "baseline_tabular_lr": m_tab_lr,
        "deployed_tabular_nlp_lr": m_nlp_lr,
        "lightgbm_benchmark": m_lgb,
    },
}

with open("app/models/adoption_risk_model.json", "w", encoding="utf-8") as f:
    json.dump(risk_export, f, separators=(",", ":"))

print(
    f"  Saved app/models/adoption_risk_model.json "
    f"({os.path.getsize('app/models/adoption_risk_model.json')/1024:.1f} KB)"
)

# ---------------------------------------------------------------------------
# 2. FUNDRAISING ALLOCATION SIMULATION (Random vs. PawLift Urgency Router)
# ---------------------------------------------------------------------------
print("\n=== [2/3] Running Fundraising Allocation Simulation ===")
# Out-of-fold risk probabilities simulate real unseen pets arriving at shelters.
# Cost assumption: $2 USD covers 1 day of basic food & care for 1 pet.
# Each $10 sponsored boosts 1 high-risk pet for 5 care days.
COST_PER_PET_BUNDLE = 10.0  # $10 = 5 days of basic care
sim_results = []
rng = np.random.default_rng(SEED)

for budget in [500, 1000, 2500, 5000]:
    n_slots = int(budget // COST_PER_PET_BUNDLE)
    # Random strategy (average over 200 trials)
    rand_hits = []
    for _ in range(200):
        idx = rng.choice(len(y_risk), size=n_slots, replace=False)
        rand_hits.append(y_risk[idx].sum())
    rand_avg = float(np.mean(rand_hits))

    # PawLift Urgency Router: fund top-K highest predicted risk pets
    top_idx = np.argsort(oof_nlp_lr)[-n_slots:]
    pawlift_hits = float(y_risk[top_idx].sum())
    uplift = (pawlift_hits / rand_avg - 1.0) * 100.0 if rand_avg > 0 else 0.0

    print(
        f"  Budget ${budget:4d} ({n_slots:3d} pets) | "
        f"Random={rand_avg:5.1f} at-risk helped | "
        f"PawLift={pawlift_hits:5.1f} at-risk helped | "
        f"Uplift=+{uplift:.1f}%"
    )
    sim_results.append(
        {
            "budget_usd": budget,
            "pets_supported": n_slots,
            "random_at_risk_reached": round(rand_avg, 1),
            "pawlift_at_risk_reached": round(pawlift_hits, 1),
            "uplift_pct": round(uplift, 1),
            "precision_random_pct": round(rand_avg / n_slots * 100.0, 1),
            "precision_pawlift_pct": round(pawlift_hits / n_slots * 100.0, 1),
        }
    )

# ---------------------------------------------------------------------------
# 3. MODEL B: PHOTO APPEAL (PetFinder.my Pawpularity Score)
# ---------------------------------------------------------------------------
print("\n=== [3/3] Training Model B: Photo Appeal ===")
pw = pd.read_csv("data/pawpularity/train.csv")
PHOTO_FEATURES = [
    "Subject Focus",
    "Eyes",
    "Face",
    "Near",
    "Action",
    "Accessory",
    "Group",
    "Collage",
    "Human",
    "Occlusion",
    "Info",
    "Blur",
]
X_pw = pw[PHOTO_FEATURES].astype(float).values
y_pw = pw["Pawpularity"].astype(float).values

kf = KFold(n_splits=5, shuffle=True, random_state=SEED)
oof_ridge = np.zeros(len(pw))
oof_pw_lgb = np.zeros(len(pw))
for tr_idx, va_idx in kf.split(X_pw):
    ridge = Ridge(alpha=5.0)
    ridge.fit(X_pw[tr_idx], y_pw[tr_idx])
    oof_ridge[va_idx] = ridge.predict(X_pw[va_idx])

    pw_lgb = lgb.LGBMRegressor(
        n_estimators=150,
        learning_rate=0.04,
        num_leaves=15,
        random_state=SEED,
        verbose=-1,
    )
    pw_lgb.fit(X_pw[tr_idx], y_pw[tr_idx])
    oof_pw_lgb[va_idx] = pw_lgb.predict(X_pw[va_idx])

rmse_mean = float(np.sqrt(mean_squared_error(y_pw, np.full_like(y_pw, y_pw.mean()))))
rmse_ridge = float(np.sqrt(mean_squared_error(y_pw, oof_ridge)))
rmse_pw_lgb = float(np.sqrt(mean_squared_error(y_pw, oof_pw_lgb)))
print(f"  Mean Baseline RMSE   = {rmse_mean:.4f}")
print(f"  Ridge (JSON) RMSE    = {rmse_ridge:.4f}")
print(f"  LightGBM Bench RMSE  = {rmse_pw_lgb:.4f}")

final_ridge = Ridge(alpha=5.0)
final_ridge.fit(X_pw, y_pw)

photo_export = {
    "model_name": "PawLift Photo Appeal (12-Attribute Ridge Regression)",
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

with open("app/models/photo_appeal_model.json", "w", encoding="utf-8") as f:
    json.dump(photo_export, f, indent=2)

# Save metrics summary for UI & Writeup
summary = {
    "datasets": {
        "adoption_rows": int(len(ad)),
        "adoption_slow_rate_pct": round(float(y_risk.mean() * 100.0), 1),
        "pawpularity_rows": int(len(pw)),
        "pawpularity_mean": round(float(y_pw.mean()), 2),
    },
    "model_a_adoption_risk": risk_export["metrics_5fold_cv"],
    "model_b_photo_appeal": photo_export["metrics_5fold_cv"],
    "allocation_simulation": sim_results,
    "unit_economics": {
        "hosting_cost_monthly_usd": 0.0,
        "inference_cost_per_1k_users_usd": 0.0,
        "bundle_size_bytes": int(
            os.path.getsize("app/models/adoption_risk_model.json")
            + os.path.getsize("app/models/photo_appeal_model.json")
        ),
        "care_cost_per_day_usd": 2.0,
        "micro_donation_usd": 2.0,
    },
}
with open("app/models/metrics_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)

# Save top 6 readable feature effects for reporting
coef_pairs = sorted(zip(TAB_FEATURES, tab_coefs), key=lambda x: abs(x[1]), reverse=True)
print("\nTop Tabular Risk/Protective Weights (log-odds per SD):")
for name, w in coef_pairs[:10]:
    direction = "Higher risk (slower)" if w > 0 else "Lower risk (faster)"
    print(f"  {name:18s}: {w:+.3f}  -> {direction}")

print("\nDone! All artifacts saved to app/models/")
