import pandas as pd
import numpy as np
import pickle
import json
from sklearn.metrics import mean_squared_error

print("Starting retraining...")

# load data
train = pd.read_csv("data/dev_data.csv")

# simulate new data
new = train.copy()

combined = pd.concat([train, new])

X = combined.drop("job_completion_min", axis=1)
y = combined["job_completion_min"]

# load model
model = pickle.load(open("models/model.pkl", "rb"))

# retrain
model.fit(X, y)

preds = model.predict(X)
rmse_new = np.sqrt(mean_squared_error(y, preds))

rmse_old = 10  # dummy baseline

improvement = rmse_old - rmse_new

action = "promoted" if improvement >= 0.5 else "kept_champion"

result = {
    "rmse_new": float(rmse_new),
    "improvement": float(improvement),
    "action": action
}

# save result
with open("results/dev_step4.json", "w") as f:
    json.dump(result, f, indent=2)

print("Retraining done")
print(result)