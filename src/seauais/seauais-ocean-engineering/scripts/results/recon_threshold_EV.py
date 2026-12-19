"""Anomaly detection on the EV test set with plot_recon_dist_with_threshold.

Mirrors the Svalbard cells of scripts/results/ship_inference_grouped.ipynb.
Run from the project root (seauais-ocean-engineering/):
    PYTHONPATH=src .venv/bin/python scripts/results/recon_threshold_EV.py

Attribution:
    Generated with Claude Code (Claude Opus 5.5, Anthropic), adapted from the
    SEAuAIS ship_inference_grouped.ipynb notebook and inference_utils.plot_helper.

    Verified by Lukas Janušauskas
"""

import datetime
import json
import os
import pickle

# Force CPU: SEAuAIS modules pick CUDA at import time (SEAuAIS_model.py:1003),
# but plot_recon_dist_with_threshold calls .numpy() on inputs, which needs CPU tensors.
# Must be set before torch is imported.
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_curve

from inference_utils.plot_helper import plot_recon_dist_with_threshold
from model_utils.config import ModelConfigLoader
from SEAuAIS.SEAuAIS_model import define_model

DATA_CONFIG = "config/data_config_EV_normal.json"
MODEL_CONFIG = "config/EV_model_config.json"
INTERIM = "data/interim"
# MSE 5%. from SEAuAIS paper
MSE_X = 0.05
SHIPS_OF_INTEREST = {
    518998865: {"color": "firebrick", "marker": "o"},  # EAGLE S
    229659000: {"color": "navy", "marker": "v"},  # VEZHEN
}

# get the config data
with open(DATA_CONFIG) as f:
    config_data = json.load(f)

# create loader and form config,
loader = ModelConfigLoader.from_json(MODEL_CONFIG)
model_name = loader.get_all_model_keys()[0]
cfg = loader.get_model_params(model_name)

model_dir = os.path.join("models", model_name)
fig_dir = os.path.join("reports", "EV")

# get cache from the training procedure
path_prefix = "" if cfg["pred_len"] == 0 else f'{cfg["pred_len"]}_'
path_stem = f'{path_prefix}{config_data["sample_rate"]}_nfeat_{cfg["n_features"]}'

# get cache of the X_test, y_test, y_time_train, etc.
with open(os.path.join(INTERIM, f"{path_stem}_train_test_data_EV.pkl"), "rb") as f:
    data = pickle.load(f)

# get data information: mean and std of features for stadartization, ship types
with open(os.path.join(INTERIM, f"{path_stem}_list_data_info_EV.pkl"), "rb") as f:
    list_data_info = pickle.load(f)

# get the test set
X_test, y_test = data["X_test"], data["y_test"]

y_mmsi_test, y_time_test, y_anomaly = data["y_mmsi_test"], data["y_time_test"], data["y_anomaly"]
print(f"Test routes: {len(X_test)}, labelled anomalies: {int(np.sum(y_anomaly))}")
if len(X_test) == 0:
    raise SystemExit("Empty test set - rebuild the data (see timestamp fix).")

df_ships = pd.read_json(os.path.join(config_data["processed_path"], "df_ships.json"))

# create_df_ships.py only stores mmsi + General Type; the plot helper needs "Ship Name"
# for legend labels. Fall back to the MMSI, with real names for the known ships.
if "Ship Name" not in df_ships.columns:
    known_names = {518998865: "EAGLE S", 229659000: "VEZHEN"}
    df_ships["Ship Name"] = [known_names.get(m, str(m)) for m in df_ships["mmsi"]]

# collect params
params = {
    k: cfg[k]
    for k in [
        "n_features", "latent_dim", "seq_len", "pred_len", "n_layers", "n_heads",
        "dim_feedforward", "num_classes", "num_pantypes", "network_mode",
        "dropout_rate", "activation_function",
    ]
}
# get means and stds (for standartization)
params["means"], params["stds"] = list_data_info[1], list_data_info[2]

# load the model and evaluate
net = define_model(params)
net.load_state_dict(
    torch.load(os.path.join(model_dir, "lowest_test_recon_model.pth"), map_location="cpu")
)
# Puts the model in inference mode. It turns off dropout rate
net.eval()

# MSE is calculated using only top 5%
top_points = round(cfg["seq_len"] * MSE_X)

# calculate reconstructions
with torch.no_grad():
    _, reconstructions, *_ = net(X_test, y_test, is_train=False, is_elim=False)

# calculate residuals
err = ((X_test.numpy() - reconstructions.numpy()) ** 2).sum(axis=2)

# deal with padding
err[(X_test.numpy() == 0).all(axis=2)] = 0


# calculate Mse 5%
mse_5pct_scores = np.zeros(len(err))
for i, route_errors in enumerate(err):

    # Handle the padded case (also covers perfect reconstruction, if that is possible here)
    nonzero_errors = route_errors[route_errors > 0]
    if len(nonzero_errors) == 0:
        # MSE 5% is initialized as 0. so if we skip, it stays 0
        continue

    largest_errors = np.sort(nonzero_errors)[-top_points:]
    mse_5pct_scores[i] = largest_errors.mean()

# Apply validation thresholding
VAL_FRACTION = 0.5
SEED = 42
VEZHEN_MMSI = 229659000

y_mmsi_test = np.asarray(y_mmsi_test).astype(np.int64)
y_anomaly = np.asarray(y_anomaly).astype(int)

other_ships = np.array(sorted(set(y_mmsi_test) - {VEZHEN_MMSI}))
rng = np.random.default_rng(SEED)
val_ships = rng.choice(other_ships, size=round(len(other_ships) * VAL_FRACTION), replace=False)

is_val = np.isin(y_mmsi_test, val_ships)
is_test = ~is_val
print(
    f"Validation: {is_val.sum()} routes / {len(val_ships)} ships, "
    f"anomalies {y_anomaly[is_val].sum()} | "
    f"Test: {is_test.sum()} routes / {len(set(y_mmsi_test[is_test]))} ships, "
    f"anomalies {y_anomaly[is_test].sum()}"
)


def report(name, threshold, scores, labels):
    """Print FPR and recall of `scores >= threshold` against `labels`."""
    flagged = scores >= threshold
    n_normal = int((labels == 0).sum())
    n_anom = int((labels == 1).sum())
    n_fp = int((flagged & (labels == 0)).sum())
    n_tp = int((flagged & (labels == 1)).sum())
    fpr_value = n_fp / n_normal if n_normal else 0.0
    recall_value = n_tp / n_anom if n_anom else float("nan")
    print(
        f"[{name}] threshold {threshold:.3f}: FPR {fpr_value:.3f} ({n_fp}/{n_normal} normal routes flagged), "
        f"recall {recall_value:.2f} ({n_tp}/{n_anom} anomalies caught)"
    )


val_scores, test_scores = mse_5pct_scores[is_val], mse_5pct_scores[is_test]
val_labels, test_labels = y_anomaly[is_val], y_anomaly[is_test]

# Threshold A (label-free): 95th percentile of the validation MSE 5% scores,
# i.e. the score above which the 5 % most poorly reconstructed validation routes lie.
# Validation contains only normal routes, so this targets a ~5 % FPR.
threshold_val = np.percentile(val_scores, 95)

# Threshold B (original notebook heuristic): ROC on the test part, argmax(2*TPR - FPR).
# Uses the test labels, so it is optimistic - kept only for comparison.
if test_labels.sum() == 0:
    raise SystemExit("No labelled anomalies in the test part - cannot compute the ROC threshold.")
fpr, tpr, thr = roc_curve(test_labels, test_scores)
threshold_roc = thr[np.argmax(2 * tpr - fpr)]

report("validation 95th pct, on validation", threshold_val, val_scores, val_labels)
report("validation 95th pct, on test", threshold_val, test_scores, test_labels)
report("ROC 2TPR-FPR, on test", threshold_roc, test_scores, test_labels)

# --- Plot the test part with the validation threshold ---
X_eval, y_eval = X_test[is_test], y_test[is_test]
y_mmsi_eval, y_time_eval = y_mmsi_test[is_test], np.asarray(y_time_test)[is_test]

fmt = lambda t: datetime.datetime.fromtimestamp(t, datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
pos, false_neg, tp = plot_recon_dist_with_threshold(
    X_eval, y_eval, y_mmsi_eval,
    None, None, None,  # no reference distribution (X_ref path is broken, line 767)
    net,
    [fmt(np.min(y_time_eval)), fmt(np.max(y_time_eval))],
    df_ships,
    threshold_val,
    test_labels,
    top_points=top_points,
    ships_of_interest={m: s for m, s in SHIPS_OF_INTEREST.items() if m in set(y_mmsi_eval)},
    save_path=fig_dir,
    fig_name=f"Recon_by_points_val_threshold_{model_name}",
    pred_len=cfg["pred_len"],
)
print(f"Flagged MMSIs: {sorted(pos)}\nTrue-positive MMSIs: {sorted(tp)}\nMissed: {sorted(false_neg)}")
