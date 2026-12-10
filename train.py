
# AI-assisted (ChatGPT), checked by me.

import json
from pathlib import Path

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score
)
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier


NUMERIC = [
    "tenure_months",
    "monthly_fee",
    "avg_speed_mbps",
    "outages_last_3m",
    "support_calls_last_3m",
    "late_payments_last_6m"
]

CATEGORICAL = ["plan", "payment_mode"]

FEATURES = NUMERIC + CATEGORICAL

TARGET = "churned"


def split_data(df, features=FEATURES):
    X_train, X_test, y_train, y_test = train_test_split(
        df[features],
        df[TARGET],
        test_size=0.25,
        stratify=df[TARGET],
        random_state=42
    )

    return X_train, X_test, y_train, y_test


def build_pipeline(model, numeric=NUMERIC,
                   categorical=CATEGORICAL):

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric),
        ("categorical", categorical_pipeline, categorical)
    ])

    pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    return pipe


def evaluate(pipe, X_test, y_test):

    pred = pipe.predict(X_test)

    return {
        "accuracy": round(accuracy_score(y_test, pred), 3),
        "precision": round(
            precision_score(y_test, pred, zero_division=0), 3
        ),
        "recall": round(
            recall_score(y_test, pred, zero_division=0), 3
        ),
        "f1": round(f1_score(y_test, pred, zero_division=0), 3),
        "confusion": confusion_matrix(
            y_test, pred, labels=[0, 1]
        ).tolist()
    }


def group_report(y_true, y_pred, groups):

    data = pd.DataFrame({
        "actual": list(y_true),
        "predicted": list(y_pred),
        "group": list(groups)
    })

    rows = []

    for group, part in data.groupby("group"):
        actual = part["actual"]
        predicted = part["predicted"]

        churners = (actual == 1).sum()

        recall = (
            ((actual == 1) & (predicted == 1)).sum() / churners
            if churners > 0 else 0.0
        )

        rows.append({
            "group": group,
            "customers": len(part),
            "actual_churn_pct": round(actual.mean() * 100, 1),
            "predicted_churn_pct": round(predicted.mean() * 100, 1),
            "recall": round(recall, 3)
        })

    return pd.DataFrame(rows).set_index("group").sort_index()


def main():

    from prep import load_raw, clean_customers

    raw = load_raw("data/customers.csv")
    df = clean_customers(raw)

    X_train, X_test, y_train, y_test = split_data(df)

    models = {
        "baseline": DummyClassifier(strategy="most_frequent"),
        "logistic": LogisticRegression(max_iter=1000),
        "logistic_balanced": LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ),
        "tree": DecisionTreeClassifier(
            max_depth=4,
            random_state=42
        )
    }

    results = {}
    fitted_models = {}

    print(f"Train rows: {len(X_train)}")
    print(f"Test rows: {len(X_test)}")

    for name, model in models.items():

        pipe = build_pipeline(model)
        pipe.fit(X_train, y_train)

        results[name] = evaluate(pipe, X_test, y_test)
        fitted_models[name] = pipe

        print(f"{name}: {results[name]}")

    # Five-fold cross-validation
    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    cv_scores = cross_val_score(
        build_pipeline(
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced"
            )
        ),
        X_train,
        y_train,
        cv=cv,
        scoring="f1"
    )

    print(
        f"Logistic balanced CV F1: "
        f"{cv_scores.mean():.3f} ± {cv_scores.std():.3f}"
    )

    # Fairness check by area type
    balanced_pipe = fitted_models["logistic_balanced"]
    balanced_predictions = balanced_pipe.predict(X_test)

    fairness = group_report(
        y_test,
        balanced_predictions,
        df.loc[X_test.index, "area_type"]
    )

    print("\nGroup Report:")
    print(fairness)

    # Data leakage experiment
    leakage_features = FEATURES + ["final_bill_raised"]

    X_train_leak, X_test_leak, y_train_leak, y_test_leak = (
        train_test_split(
            df[leakage_features],
            df[TARGET],
            test_size=0.25,
            stratify=df[TARGET],
            random_state=42
        )
    )

    leakage_pipe = build_pipeline(
        LogisticRegression(max_iter=1000),
        numeric=NUMERIC,
        categorical=CATEGORICAL + ["final_bill_raised"]
    )

    leakage_pipe.fit(X_train_leak, y_train_leak)

    results["leakage"] = evaluate(
        leakage_pipe, X_test_leak, y_test_leak
    )

    print("\nLeakage Run:")
    print(results["leakage"])

    # Save all five model results
    output_dir = Path("out")
    output_dir.mkdir(exist_ok=True)

    with open(output_dir / "metrics.json", "w") as file:
        json.dump(results, file, indent=4)

    return 0


if __name__ == "__main__":
    import sys
    sys.exit(main())
