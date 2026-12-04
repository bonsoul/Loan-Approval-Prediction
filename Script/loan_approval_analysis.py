from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "Data" / "loan_approval_dataset.csv"

NUMERIC_FEATURES = [
    "no_of_dependents",
    "income_annum",
    "loan_amount",
    "loan_term",
    "cibil_score",
    "residential_assets_value",
    "commercial_assets_value",
    "luxury_assets_value",
    "bank_asset_value",
]


def load_data() -> pd.DataFrame:
    data = pd.read_csv(DATA_PATH)
    data.columns = data.columns.str.strip()
    for column in data.select_dtypes(include=["object", "string"]).columns:
        data[column] = data[column].str.strip()
    data["residential_assets_value"] = data["residential_assets_value"].abs()
    return data


def print_summary(data: pd.DataFrame) -> None:
    print("\nLoan Approval Analysis")
    print("=" * 24)
    print(f"Records: {len(data):,}")
    print(f"Features: {len(data.columns) - 1}")
    print(f"Missing values: {int(data.isna().sum().sum())}")
    print(f"Duplicate rows: {int(data.duplicated().sum())}")
    print("\nLoan status:")
    print(data["loan_status"].value_counts().to_string())


def train_baseline(data: pd.DataFrame) -> None:
    features = data[NUMERIC_FEATURES]
    target = data["loan_status"].map({"Approved": 1, "Rejected": 0})

    train_features, test_features, train_target, test_target = train_test_split(
        features,
        target,
        test_size=0.30,
        random_state=18,
        stratify=target,
    )

    model = Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "logistic_regression",
                LogisticRegression(random_state=18, max_iter=1000),
            ),
        ]
    )
    model.fit(train_features, train_target)

    print(f"\nTraining accuracy: {model.score(train_features, train_target):.1%}")
    print(f"Test accuracy:     {model.score(test_features, test_target):.1%}")
    print(
        "\n"
        + classification_report(
            test_target,
            model.predict(test_features),
            target_names=["Rejected", "Approved"],
        )
    )


def main() -> None:
    data = load_data()
    print_summary(data)
    train_baseline(data)


if __name__ == "__main__":
    main()
