from fastapi import FastAPI
import pickle
import pandas as pd

from data_model import WaterPotabilityInput



app = FastAPI(
        title="Water Potability Prediction API",
        description="API for predicting water potability using a trained Random Forest model"
)
path = r"E:\udemy_MLOPS\dataThinkers_youtube\water_portability_pipeline_dvc\data\models\random_forest_model.pkl"
model = pickle.load(open(path, "rb"))

@app.get("/")
def read_root():
    return {"message": "Welcome to the Water Potability Prediction API"}


@app.post("/predict")
def predict_potability(water: WaterPotabilityInput):
    input_data = pd.DataFrame([water.dict()])
    prediction = model.predict(input_data)

    if prediction[0] == 1:
        return {"potability": "Potable"}
    else:
        return {"potability": "Not Potable"}
    
