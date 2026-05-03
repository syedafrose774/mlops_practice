import pandas as pd
import numpy as np
import pickle
import json

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error

# LOAD DATA (this was missing or wrong)
df = pd.read_csv("data/dev_data.csv")

# FEATURES + TARGET
X = df.drop("job_completion_min", axis=1)
y = df["job_completion_min"]

# SPLIT
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# TRAIN
model = LinearRegression()
model.fit(X_train, y_train)

# PREDICT
preds = model.predict(X_test)

# METRIC
rmse = np.sqrt(mean_squared_error(y_test, preds))

# SAVE MODEL
pickle.dump(model, open("models/model.pkl", "wb"))

# SAVE RESULT
json.dump({
    "rmse": float(rmse)
}, open("results/dev_step1.json", "w"), indent=2)

print("Training done successfully")