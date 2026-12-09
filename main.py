from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import numpy as np

app = FastAPI(title="House Price Prediction API")

with open("model.pkl", "rb") as file:
    model = pickle.load(file)

class HouseInput(BaseModel):
    area_sqft: float
    bedrooms: int
    age_years: int

@app.get("/")
def home():
    return {"message": "House Price Prediction API is live. Go to /docs to test."}

@app.post("/predict")
def predict_price(data: HouseInput):
    features = np.array([[data.area_sqft, data.bedrooms, data.age_years]])
    prediction = model.predict(features)[0]
    return {
        "area_sqft": data.area_sqft,
        "bedrooms": data.bedrooms,
        "age_years": data.age_years,
        "predicted_price": round(float(prediction), 2)
    }
