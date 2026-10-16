import pandas as pd


MODELS = {
    "Random Forest":
        "results/ember_random_forest_monthly_monitoring.csv",

    "Logistic Regression":
        "results/ember_logistic_regression_monthly_monitoring.csv",

    "XGBoost":
        "results/ember_xgboost_monthly_monitoring.csv",

    "LightGBM":
        "results/ember_lightgbm_monthly_monitoring.csv"
}


results = []


for model, file in MODELS.items():

    d = pd.read_csv(file)

    # First 6 months = reference/calibration
    development = d.iloc[:6].copy()

    # Last 6 months = deployment/test
    test = d.iloc[6:].copy()

    # --------------------------------------------------------
    # Calibration thresholds from January-June only
    # --------------------------------------------------------

    confidence_threshold = development[
        "mean_confidence"
    ].quantile(0.25)

    entropy_threshold = development[
        "mean_entropy"
    ].quantile(0.75)

    feature_threshold = development[
        "mean_ks"
    ].quantile(0.75)

    shift_threshold = development[
        "prediction_shift_pct"
    ].quantile(0.75)

    # --------------------------------------------------------
    # Four abnormal signals
    # --------------------------------------------------------

    test["abnormal_count"] = (
        (test["mean_confidence"] < confidence_threshold).astype(int)
        + (test["mean_entropy"] > entropy_threshold).astype(int)
        + (test["mean_ks"] > feature_threshold).astype(int)
        + (test["prediction_shift_pct"] > shift_threshold).astype(int)
    )

    # 3-of-4 rule
    test["raw_warning"] = (
        test["abnormal_count"] >= 3
    )

    # Two consecutive months
    test["persistent_warning"] = (
        test["raw_warning"]
        & test["raw_warning"].shift(1).fillna(False)
    )

    # --------------------------------------------------------
    # Next-month degradation event
    # --------------------------------------------------------

    test["next_recall"] = test["recall"].shift(-1)

    test["future_event"] = (
        test["recall"] - test["next_recall"] >= 0.10
    )

    # December has no January observation
    evaluable = test.dropna(
        subset=["next_recall"]
    ).copy()

    # --------------------------------------------------------
    # Print results
    # --------------------------------------------------------

    print("\n" + "=" * 60)
    print(model.upper())
    print("=" * 60)

    print("\nCalibration thresholds:")
    print(
        f"Confidence: {confidence_threshold:.6f}\n"
        f"Entropy:    {entropy_threshold:.6f}\n"
        f"Feature KS: {feature_threshold:.6f}\n"
        f"Shift:      {shift_threshold:.6f}"
    )

    print(
        "\nRaw 3-of-4 warnings:",
        int(evaluable["raw_warning"].sum())
    )

    print(
        "Persistent warnings:",
        int(evaluable["persistent_warning"].sum())
    )

    print(
        "Degradation events:",
        int(evaluable["future_event"].sum())
    )

    print("\nPersistent warning months:")

    warnings = evaluable[
        evaluable["persistent_warning"]
    ][
        ["month", "abnormal_count", "future_event"]
    ]

    if len(warnings) == 0:
        print("None")
    else:
        print(
            warnings.to_string(index=False)
        )

    results.append({
        "model": model,
        "test_months": len(evaluable),
        "degradation_events": int(
            evaluable["future_event"].sum()
        ),
        "raw_warnings": int(
            evaluable["raw_warning"].sum()
        ),
        "persistent_warnings": int(
            evaluable["persistent_warning"].sum()
        )
    })


# ------------------------------------------------------------
# Save summary
# ------------------------------------------------------------

summary = pd.DataFrame(results)

summary.to_csv(
    "results/ember_persistent_warning_summary.csv",
    index=False
)

print("\n" + "=" * 60)
print("EMBER SUMMARY")
print("=" * 60)

print(
    summary.to_string(index=False)
)

print(
    "\nSaved:"
    "\nresults/ember_persistent_warning_summary.csv"
)