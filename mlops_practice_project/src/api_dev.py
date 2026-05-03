from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import json
import time

app = FastAPI()

# load model
model = pickle.load(open("models/model.pkl", "rb"))

# input schema
class InputData(BaseModel):
    gpu_memory_gb: int
    batch_size: int
    model_params_millions: int
    queue_depth: int

# health endpoint
@app.get("/")
def home():
    return {"status": "running"}

# prediction endpoint + logging
@app.post("/predict")
def predict(data: InputData):
    values = [[
        data.gpu_memory_gb,
        data.batch_size,
        data.model_params_millions,
        data.queue_depth
    ]]

    pred = model.predict(values)[0]

    # logging
    log = {
        "timestamp": time.time(),
        "input": data.dict(),
        "prediction": float(pred)
    }

    with open("logs/dev_logs.jsonl", "a") as f:
        f.write(json.dumps(log) + "\n")

    return {"prediction": float(pred)}