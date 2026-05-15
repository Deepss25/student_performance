from fastapi import FastAPI
import pickle
import pandas as pd

app = FastAPI()

model = pickle.load(open("model.pkl", "rb"))
preprocessor = pickle.load(open("preprocessor.pkl", "rb"))

@app.get("/")
def home():
    return {"message": "ML Project Running"}

@app.post("/predict")
def predict(data: dict):

    df = pd.DataFrame([data])

    transformed = preprocessor.transform(df)

    prediction = model.predict(transformed)

    return {"prediction": float(prediction[0])}