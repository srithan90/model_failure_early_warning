import pandas as pd


MODELS = {
    "Random Forest":
        "results/bodmas_random_forest_monthly_monitoring.csv",
    "Logistic Regression":
        "results/bodmas_logistic_regression_monthly_monitoring.csv",
    "XGBoost":
        "results/bodmas_xgboost_monthly_monitoring.csv",
    "LightGBM":
        "results/bodmas_lightgbm_monthly_monitoring.csv"
}


results = []


for model, file in MODELS.items():

    d = pd.read_csv(file)

    development = d[
        d["month"].str[:4] == "2019"
    ].copy()

    test = d[
        d["month"].str[:4] == "2020"
    ].copy()

    # Calibration thresholds from 2019 only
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

    # Four abnormal signals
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

    # Next-month degradation event
    test["next_recall"] = test["recall"].shift(-1)

    test["future_event"] = (
        test["recall"] - test["next_recall"] >= 0.10
    )

    # Last month has no next month
    evaluable = test.dropna(
        subset=["next_recall"]
    )

    print("\n" + "=" * 60)
    print(model.upper())
    print("=" * 60)

    print(
        f"Calibration thresholds:"
        f"\n  Confidence: {confidence_threshold:.6f}"
        f"\n  Entropy:    {entropy_threshold:.6f}"
        f"\n  Feature KS: {feature_threshold:.6f}"
        f"\n  Shift:      {shift_threshold:.6f}"
    )

    print(
        f"\nRaw 3-of-4 warnings: "
        f"{int(evaluable['raw_warning'].sum())}"
    )

    print(
        f"Persistent warnings: "
        f"{int(evaluable['persistent_warning'].sum())}"
    )

    print(
        f"Degradation events: "
        f"{int(evaluable['future_event'].sum())}"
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


summary = pd.DataFrame(results)

summary.to_csv(
    "results/bodmas_persistent_warning_summary.csv",
    index=False
)

print("\n" + "=" * 60)
print("BODMAS SUMMARY")
print("=" * 60)

print(summary.to_string(index=False))

print(
    "\nSaved:"
    "\nresults/bodmas_persistent_warning_summary.csv"
)