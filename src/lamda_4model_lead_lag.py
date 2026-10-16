from pathlib import Path

import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

RESULTS = Path("results")

RF_FILE = RESULTS / "step10_lead_lag.csv"
LR_FILE = RESULTS / "lamda_logistic_regression_lead_lag.csv"
XGB_FILE = RESULTS / "lamda_xgboost_lead_lag.csv"
LGBM_FILE = RESULTS / "lamda_lightgbm_lead_lag.csv"

OUTPUT_FILE = RESULTS / "lamda_4model_lead_lag_summary.csv"


# ============================================================
# LOAD RANDOM FOREST
# ============================================================

print("=" * 70)
print("LAMDA 4-MODEL LEAD-LAG COMPARISON")
print("=" * 70)

print("\nLoading Random Forest:")
print(RF_FILE)

rf = pd.read_csv(RF_FILE)

# Convert original RF column names to common format
rf = rf.rename(columns={
    "Signal": "signal",
    "Pearson_Next_Recall": "pearson_r",
    "Pearson_p_Next_Recall": "pearson_p",
    "Spearman_Next_Recall": "spearman_r",
    "Spearman_p_Next_Recall": "spearman_p",
    "Observations": "observations"
})

rf["model"] = "Random Forest"

rf = rf[
    [
        "model",
        "signal",
        "pearson_r",
        "pearson_p",
        "spearman_r",
        "spearman_p",
        "observations"
    ]
]


# ============================================================
# LOAD OTHER MODELS
# ============================================================

files = [
    (LR_FILE, "Logistic Regression"),
    (XGB_FILE, "XGBoost"),
    (LGBM_FILE, "LightGBM")
]

frames = [rf]

for file, model_name in files:

    print(f"\nLoading {model_name}:")
    print(file)

    if not file.exists():
        print(f"WARNING: File not found: {file}")
        continue

    df = pd.read_csv(file)

    # Make sure model name is correct
    df["model"] = model_name

    df = df[
        [
            "model",
            "signal",
            "pearson_r",
            "pearson_p",
            "spearman_r",
            "spearman_p",
            "observations"
        ]
    ]

    frames.append(df)


# ============================================================
# COMBINE ALL FOUR MODELS
# ============================================================

combined = pd.concat(
    frames,
    ignore_index=True
)


# ============================================================
# MODEL ORDER
# ============================================================

model_order = [
    "Random Forest",
    "Logistic Regression",
    "XGBoost",
    "LightGBM"
]

combined["model"] = pd.Categorical(
    combined["model"],
    categories=model_order,
    ordered=True
)

combined = combined.sort_values(
    ["model", "signal"]
).reset_index(drop=True)


# ============================================================
# SAVE
# ============================================================

combined.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# DISPLAY COMPLETE RESULT
# ============================================================

print("\n" + "=" * 70)
print("COMPLETE LAMDA 4-MODEL LEAD-LAG RESULTS")
print("=" * 70)

print()

print(
    combined.to_string(index=False)
)

print()

print("Saved to:")
print(OUTPUT_FILE)


# ============================================================
# MODEL-WISE SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("MODEL-WISE SUMMARY")
print("=" * 70)

for model in model_order:

    model_df = combined[
        combined["model"] == model
    ]

    if model_df.empty:
        continue

    print(f"\n{model}")
    print("-" * 60)

    print(
        model_df[
            [
                "signal",
                "pearson_r",
                "pearson_p",
                "spearman_r",
                "spearman_p",
                "observations"
            ]
        ].to_string(index=False)
    )


print("\nDone.")