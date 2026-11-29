from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[1]
EDA_SNAPSHOT = REPO_DIR / ".streamlit-eda-cache-snapshot.zip"
MODEL_FILE = REPO_DIR / "HW1_Regression_model.pickle"
SPLITS = {"Трейн": "train", "Тест": "test"}
NUMERIC_SUFFIXES = {
    "engine": r"\s+CC$",
    "mileage": r"\s+(?:kmpl|km/kg)$",
    "max_power": r"\s+bhp$",
}
CATEGORY_FIELDS = {
    "fuel": ("Тип топлива", "Diesel"),
    "seller_type": ("Тип продавца", "Individual"),
    "transmission": ("Коробка передач", "Manual"),
    "owner": ("Категория владельца", "First Owner"),
    "seats": ("Число мест", 5),
}
