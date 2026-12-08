from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from ml.data import process_data
from ml.model import (
    compute_model_metrics,
    inference,
    load_model,
    performance_on_categorical_slice,
    save_model,
    train_model,
)

PROJECT_PATH = Path(__file__).resolve().parent

# DO NOT MODIFY
cat_features = [
    "workclass",
    "education",
    "marital-status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "native-country",
]


def main():
    data = pd.read_csv(PROJECT_PATH / "data" / "census.csv")
    train, test = train_test_split(
        data, test_size=0.2, random_state=42, stratify=data["salary"]
    )
    X_train, y_train, encoder, lb = process_data(
        train, categorical_features=cat_features, label="salary"
    )
    X_test, y_test, _, _ = process_data(
        test,
        categorical_features=cat_features,
        label="salary",
        training=False,
        encoder=encoder,
        lb=lb,
    )

    model_dir = PROJECT_PATH / "model"
    model_dir.mkdir(exist_ok=True)
    model_path = model_dir / "model.pkl"
    save_model(train_model(X_train, y_train), model_path)
    save_model(encoder, model_dir / "encoder.pkl")
    model = load_model(model_path)

    overall_metrics = compute_model_metrics(y_test, inference(model, X_test))
    print(format_metrics(*overall_metrics))

    with (PROJECT_PATH / "slice_output.txt").open("w", encoding="utf-8") as report:
        for column in cat_features:
            for value, count in test[column].value_counts().sort_index().items():
                metrics = performance_on_categorical_slice(
                    test, column, value, cat_features, "salary",
                    encoder, lb, model,
                )
                print(f"{column}: {value}, Count: {count:,}", file=report)
                print(format_metrics(*metrics), file=report)


def format_metrics(precision, recall, f1):
    return f"Precision: {precision:.4f} | Recall: {recall:.4f} | F1: {f1:.4f}"


if __name__ == "__main__":
    main()
