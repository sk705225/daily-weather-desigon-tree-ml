from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "daily_weather.csv"
OUTPUT_DIR = BASE_DIR / "outputs"


def load_dataset() -> pd.DataFrame:
    """Load the daily weather dataset."""
    return pd.read_csv(DATA_PATH)


def prepare_data(df: pd.DataFrame):
    """Separate weather features and target labels."""
    feature_columns = [
        "temperature_c",
        "humidity_percent",
        "wind_speed_kmph",
        "pressure_hpa",
        "cloud_cover_percent",
        "rainfall_mm",
    ]
    x = df[feature_columns]
    y = df["weather_label"]
    return train_test_split(x, y, test_size=0.25, random_state=42, stratify=y)


def train_model(x_train: pd.DataFrame, y_train: pd.Series) -> DecisionTreeClassifier:
    """Train a Decision Tree classifier."""
    model = DecisionTreeClassifier(
        criterion="entropy",
        max_depth=4,
        random_state=42,
    )
    model.fit(x_train, y_train)
    return model


def save_metrics(y_test: pd.Series, y_pred: pd.Series) -> None:
    """Save model accuracy and classification report."""
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    metrics_text = (
        "Daily Weather Decision Tree Classification Results\n"
        "=================================================\n\n"
        f"Accuracy: {accuracy:.2%}\n\n"
        "Classification Report:\n"
        f"{report}\n"
    )
    (OUTPUT_DIR / "model_metrics.txt").write_text(metrics_text, encoding="utf-8")
    print(metrics_text)


def save_confusion_matrix(y_test: pd.Series, y_pred: pd.Series) -> None:
    """Create and save a confusion matrix chart."""
    labels = ["No Rain", "Rain"]
    matrix = confusion_matrix(y_test, y_pred, labels=labels)

    plt.figure(figsize=(7, 5))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
    )
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "confusion_matrix.png", dpi=180)
    plt.close()


def save_decision_tree(model: DecisionTreeClassifier, feature_names: list[str]) -> None:
    """Create and save the trained Decision Tree visualization."""
    plt.figure(figsize=(18, 10))
    plot_tree(
        model,
        feature_names=feature_names,
        class_names=model.classes_,
        filled=True,
        rounded=True,
        fontsize=9,
    )
    plt.title("Decision Tree for Daily Weather Classification")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "decision_tree.png", dpi=180)
    plt.close()


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    df = load_dataset()

    x_train, x_test, y_train, y_test = prepare_data(df)
    model = train_model(x_train, y_train)
    y_pred = model.predict(x_test)

    save_metrics(y_test, y_pred)
    save_confusion_matrix(y_test, y_pred)
    save_decision_tree(model, list(x_train.columns))

    print(f"Output files saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
