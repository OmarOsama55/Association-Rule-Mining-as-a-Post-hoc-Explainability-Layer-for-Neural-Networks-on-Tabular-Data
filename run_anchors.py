# ============================================================
# run_anchors.py  —  Anchors baseline for the XAI comparison
#
# Rebuilds the two files that Explain.ipynb cells 61 and 63 read:
#   anchors_real_summary.csv   (one row: fidelity, coverage, size, runtime)
#   example_anchors.csv        (anchor for each of the 3 example patients)
#
# Inputs (written by Explain.ipynb):
#   cell 59 -> nn_state.pt, X_train_np.npy, X_test_np.npy, feature_names.json
#   cell 62 -> example_patients.npy, example_patients_meta.json
#
# Run from the folder that holds those files:
#   conda activate heart_nn
#   python run_anchors.py
# ============================================================

import json
import os
import time

import numpy as np
import pandas as pd
import torch
from torch import nn

try:
    from alibi.explainers import AnchorTabular
except ImportError as e:
    raise SystemExit(f"Could not import alibi's AnchorTabular. The real error is:\n  {e!r}")

SEED = 42
N_INSTANCES = 150          # same number of test records SHAP is evaluated on (cell 56)
THRESHOLD = 0.95           # alibi default precision threshold
DISC_PERC = (25, 50, 75)   # quartile bins, alibi default

needed = ["nn_state.pt", "X_train_np.npy", "X_test_np.npy", "feature_names.json",
          "example_patients.npy", "example_patients_meta.json"]
missing = [f for f in needed if not os.path.exists(f)]
if missing:
    raise SystemExit(f"Missing {missing}. Run Explain cells 59 and 62 first, "
                     f"then run this script from the same folder.")

np.random.seed(SEED)
torch.manual_seed(SEED)

# ------------------------------------------------------------
# 1) Rebuild the baseline network (same layers as HeartDiseaseModelV2.model)
# ------------------------------------------------------------
feature_names = json.load(open("feature_names.json"))
X_train = np.load("X_train_np.npy").astype(np.float32)
X_test = np.load("X_test_np.npy").astype(np.float32)

model = nn.Sequential(
    nn.Linear(len(feature_names), 64), nn.BatchNorm1d(64), nn.ReLU(), nn.Dropout(0.2),
    nn.Linear(64, 32), nn.BatchNorm1d(32), nn.ReLU(), nn.Dropout(0.2),
    nn.Linear(32, 1),
)
model.load_state_dict(torch.load("nn_state.pt", map_location="cpu"))
model.eval()


def predict_class(x):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim == 1:
        x = x.reshape(1, -1)
    with torch.no_grad():
        p = torch.sigmoid(model(torch.tensor(x))).numpy().flatten()
    return (p >= 0.5).astype(int)


# ------------------------------------------------------------
# 2) Fit Anchors on the training data
# ------------------------------------------------------------
explainer = AnchorTabular(predict_class, feature_names, seed=SEED)
explainer.fit(X_train, disc_perc=DISC_PERC)

# ------------------------------------------------------------
# 3) Explain the first N_INSTANCES test records
# ------------------------------------------------------------
X_eval = X_test[:N_INSTANCES]
precisions, coverages, sizes = [], [], []
t0 = time.time()
for i, x in enumerate(X_eval):
    exp = explainer.explain(x, threshold=THRESHOLD)
    precisions.append(float(exp.precision))
    coverages.append(float(exp.coverage))
    sizes.append(len(exp.anchor))
    if (i + 1) % 25 == 0:
        print(f"  explained {i + 1}/{len(X_eval)}")
runtime = (time.time() - t0) / len(X_eval)

summary = {
    "method": "Anchors (alibi)",
    "fidelity": float(np.mean(precisions)),        # mean anchor precision w.r.t. the network
    "coverage": float(np.mean(coverages)),         # mean anchor generality
    "avg_explanation_size": float(np.mean(sizes)), # mean number of conditions
    "runtime_per_instance_s": float(runtime),
}
pd.DataFrame([summary]).to_csv("anchors_real_summary.csv", index=False)
print("\nSaved anchors_real_summary.csv")
print(summary)

# ------------------------------------------------------------
# 4) Anchors for the three example patients (qualitative table)
# ------------------------------------------------------------
patients = np.load("example_patients.npy").astype(np.float32)
meta = json.load(open("example_patients_meta.json"))
rows = []
for label, x in zip(meta["labels"], patients):
    exp = explainer.explain(x, threshold=THRESHOLD)
    rows.append({"label": label,
                 "anchor": " AND ".join(exp.anchor) if exp.anchor else "(empty anchor)",
                 "precision": float(exp.precision),
                 "coverage": float(exp.coverage)})
pd.DataFrame(rows).to_csv("example_anchors.csv", index=False)
print("\nSaved example_anchors.csv")
print(pd.DataFrame(rows).to_string(index=False))