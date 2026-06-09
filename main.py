from fastapi import FastAPI
import numpy as np
import pickle
import uvicorn

# Load model and scaler
with open("advertising_model.pkl", "rb") as f:
    artifact = pickle.load(f)

model = artifact["model"]
scaler = artifact["scaler"]

# Initialize FastAPI
app = FastAPI(title="Advertising Sales Prediction API")

@app.get("/")
def home():
    return {"message": "Advertising Sales Prediction API is running!"}

@app.post("/predict")
def predict(tv: float, radio: float, newspaper: float):
    # Prepare input
    input_data = np.array([[tv, radio, newspaper]])
    scaled_data = scaler.transform(input_data)
    prediction = model.predict(scaled_data)[0]

    return {
        "tv_budget": tv,
        "radio_budget": radio,
        "newspaper_budget": newspaper,
        "predicted_sales": round(float(prediction), 2)
    }

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
