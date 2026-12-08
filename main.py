from pathlib import Path

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from ml.data import apply_label, process_data
from ml.model import inference, load_model
from train_model import cat_features


# DO NOT MODIFY
class Data(BaseModel):
    age: int = Field(..., example=37)
    workclass: str = Field(..., example="Private")
    fnlgt: int = Field(..., example=178356)
    education: str = Field(..., example="HS-grad")
    education_num: int = Field(..., example=10, alias="education-num")
    marital_status: str = Field(
        ..., example="Married-civ-spouse", alias="marital-status"
    )
    occupation: str = Field(..., example="Prof-specialty")
    relationship: str = Field(..., example="Husband")
    race: str = Field(..., example="White")
    sex: str = Field(..., example="Male")
    capital_gain: int = Field(..., example=0, alias="capital-gain")
    capital_loss: int = Field(..., example=0, alias="capital-loss")
    hours_per_week: int = Field(..., example=40, alias="hours-per-week")
    native_country: str = Field(..., example="United-States", alias="native-country")


MODEL_DIR = Path(__file__).resolve().parent / "model"
encoder = load_model(MODEL_DIR / "encoder.pkl")
model = load_model(MODEL_DIR / "model.pkl")
app = FastAPI()


@app.get("/")
def get_root():
    """Return a welcome message."""
    return {"message": "Hello from the API!"}


@app.post("/data/")
def post_inference(data: Data):
    """Predict the income category for one census record."""
    # Preserve the original census column names, including hyphens.
    record = pd.DataFrame([data.model_dump(by_alias=True)])
    features, _, _, _ = process_data(
        record,
        categorical_features=cat_features,
        training=False,
        encoder=encoder,
    )
    return {"result": apply_label(inference(model, features))}
