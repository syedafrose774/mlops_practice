import pandas as pd
import json

# load training data
train = pd.read_csv("data/dev_data.csv")

# load logs
logs = [json.loads(line) for line in open("logs/dev_logs.jsonl")]

# extract inputs
live_df = pd.DataFrame([l["input"] for l in logs])

alerts = []

def check(feature, threshold):
    train_mean = train[feature].mean()
    live_mean = live_df[feature].mean()
    shift = abs(train_mean - live_mean)

    status = "ALERT" if shift > threshold else "OK"

    alerts.append({
        "feature": feature,
        "train_mean": train_mean,
        "live_mean": live_mean,
        "shift": shift,
        "threshold": threshold,
        "status": status
    })

check("model_params_millions", 500)
check("queue_depth", 5)

json.dump({
    "alerts": alerts
}, open("results/dev_step3.json", "w"), indent=2)

print("Monitoring done")