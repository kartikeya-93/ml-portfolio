"""Train a repeat-purchase model and evaluate it on later scoring dates."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from snapshots import DEVELOPMENT_DATES, HOLDOUT_DATES, OUTCOME_WINDOW, build_snapshot, load_orders


FEATURES = [
    "recency_days",
    "prior_orders",
    "orders_last_90d",
    "merchandise_value_last_90d_gbp",
]
TARGET = "returned_30d"


def evaluate_holdout(orders):
    """Fit on development cohorts and score each holdout month with the same model."""
    if DEVELOPMENT_DATES.max() + OUTCOME_WINDOW > HOLDOUT_DATES.min():
        raise ValueError("Development outcomes must end before holdout scoring begins.")

    development = pd.concat(
        [build_snapshot(orders, date) for date in DEVELOPMENT_DATES], ignore_index=True
    )
    model = make_pipeline(
        FunctionTransformer(np.log1p),
        StandardScaler(),
        LogisticRegression(),
    )
    model.fit(development[FEATURES], development[TARGET])

    results = []
    for date in HOLDOUT_DATES:
        cohort = build_snapshot(orders, date)
        actual = cohort[TARGET]
        scores = {
            "Recency baseline": -cohort["recency_days"],
            "Logistic regression": model.predict_proba(cohort[FEATURES])[:, 1],
        }
        for name, ranking in scores.items():
            results.append({
                "Scoring date": date.date(),
                "Method": name,
                "Customers": len(cohort),
                "Repeat rate": actual.mean(),
                "Average precision": average_precision_score(actual, ranking),
                "ROC AUC": roc_auc_score(actual, ranking),
            })
    return pd.DataFrame(results)


if __name__ == "__main__":
    report = evaluate_holdout(load_orders())
    print(report.to_string(index=False, formatters={
        "Repeat rate": "{:.1%}".format,
        "Average precision": "{:.3f}".format,
        "ROC AUC": "{:.3f}".format,
    }))
