import pandas as pd
t = pd.read_csv("True.csv"); t["label"] = "REAL"
f = pd.read_csv("Fake.csv"); f["label"] = "FAKE"
df = pd.concat([t, f])
df["text"] = df["title"] + ". " + df["text"]
df[["text", "label"]].sample(frac=1, random_state=42).to_csv("isot.csv", index=False)