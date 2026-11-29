import pickle

import pandas as pd

from .constants import MODEL_FILE, NUMERIC_SUFFIXES


def load_model():
    with MODEL_FILE.open("rb") as file:
        return pickle.load(file)

def model_coefficients(artifact):
    ridge = artifact["pipeline"].named_steps["ridge"]
    return pd.DataFrame({
        "Признак": artifact["feature_columns"],
        "Коэффициент": ridge.coef_,
    })

def predict_prices(data, artifact):
    medians = artifact["medians"]
    cat_features = artifact["cat_features"]
    input_columns = medians.index.union(cat_features, sort=False)
    missing = input_columns.difference(data.columns, sort=False)
    if len(missing):
        raise ValueError(f"В CSV не хватает столбцов: {', '.join(missing)}.")
    if data.empty:
        raise ValueError("В CSV нет строк с автомобилями.")

    cars = data[input_columns].copy()
    for column in medians.index:
        values = cars[column]
        if column in NUMERIC_SUFFIXES:
            values = values.astype("string").str.strip().str.replace(
                NUMERIC_SUFFIXES[column], 
                "", 
                regex=True,
            )
        cars[column] = pd.to_numeric(values, errors="coerce")
    cars = cars.fillna(medians).astype({"engine": int, "seats": int})

    encoded = artifact["encoder"].transform(cars[cat_features])
    features = cars.drop(columns=cat_features).join(encoded)
    return artifact["pipeline"].predict(features[artifact["feature_columns"]])
