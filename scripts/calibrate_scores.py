"""Fit temperature scaling on a dedicated APTOS calibration partition.

The calibration examples are excluded from gradient training and from validation-
based model selection. The fixed test split is scored only after temperature is
fitted. This dataset has appeared in earlier project reports, so results remain
retrospective rather than pristine confirmatory evidence.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pipeline import Fundus, load_model, manifest
from torch.utils.data import DataLoader


def softmax_rows(z):
    z = z - z.max(axis=1, keepdims=True)
    exp_z = np.exp(z)
    return exp_z / exp_z.sum(axis=1, keepdims=True)


def nll(y, p):
    return float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1.0)).mean())


def ece_equal_width(y, p, bins=10):
    confidence = p.max(axis=1)
    correct = (p.argmax(axis=1) == y).astype(float)
    edges = np.linspace(0.0, 1.0, bins + 1)
    rows, weighted_error = [], 0.0
    for idx in range(bins):
        lower, upper = edges[idx], edges[idx + 1]
        mask = (confidence >= lower) & ((confidence < upper) if idx < bins - 1 else (confidence <= upper))
        count = int(mask.sum())
        mean_conf = float(confidence[mask].mean()) if count else None
        accuracy = float(correct[mask].mean()) if count else None
        if count:
            weighted_error += count / len(y) * abs(mean_conf - accuracy)
        rows.append({"bin": idx + 1, "lower": float(lower), "upper": float(upper), "count": count,
                     "mean_confidence": mean_conf, "accuracy": accuracy})
    return float(weighted_error), rows


def metric_set(y, p):
    pred = p.argmax(axis=1)
    ece, bins = ece_equal_width(y, p, bins=10)
    onehot = np.eye(5)[y]
    return {
        "n": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, labels=np.arange(5), average="macro", zero_division=0)),
        "quadratic_weighted_kappa": float(cohen_kappa_score(y, pred, labels=np.arange(5), weights="quadratic")),
        "negative_log_likelihood": nll(y, p),
        "multiclass_brier_score": float(np.mean(np.sum((p - onehot) ** 2, axis=1))),
        "expected_calibration_error_10_bins": ece,
        "reliability_bins": bins,
    }


def infer_logits(net, frame, cfg, device):
    loader = DataLoader(
        Fundus(frame, int(cfg["image_size"]), False, cfg.get("image_geometry", "stretch")),
        batch_size=int(cfg["batch_size"]), shuffle=False, num_workers=0,
    )
    ids, labels, logits = [], [], []
    net.eval()
    with torch.inference_mode():
        for x, y, names in loader:
            z = net(x.to(device)).cpu().numpy()
            ids.extend(names)
            labels.extend(y.numpy().tolist())
            logits.extend(z.tolist())
    return np.asarray(ids), np.asarray(labels, dtype=int), np.asarray(logits, dtype=np.float64)


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    checkpoint = ROOT / "artifacts/checkpoints/best_model.pt"
    net, ck = load_model(checkpoint, device)
    cfg = ck["config"]
    rows = manifest(float(cfg["validation_fraction"]), int(ck["seed"]), save=False, cfg=cfg)
    calibration = rows.loc[rows.split == "calibration"].reset_index(drop=True)
    test = rows.loc[rows.split == "test"].reset_index(drop=True)
    if calibration.empty:
        raise RuntimeError("No calibration partition. Set calibration_fraction in configs/aptos.yaml and retrain.")
    print(f"Scoring fixed model on calibration={len(calibration)} and test={len(test)} real APTOS images…", flush=True)
    cal_ids, y_cal, z_cal = infer_logits(net, calibration, cfg, device)
    test_ids, y_test, z_test = infer_logits(net, test, cfg, device)

    def objective(log_temperature):
        temperature = float(np.exp(log_temperature))
        scaled = z_cal / temperature
        return float(np.mean(logsumexp(scaled, axis=1) - scaled[np.arange(len(y_cal)), y_cal]))

    # Search in log(T): broad positive range; one scalar, no test-set tuning.
    fit = minimize_scalar(objective, bounds=(-5.0, 5.0), method="bounded", options={"xatol": 1e-8})
    temperature = float(np.exp(fit.x))
    if abs(fit.x) > 4.99:
        raise RuntimeError("Temperature optimum reached the search boundary; expand the range before reporting.")
    p_cal_raw = softmax_rows(z_cal)
    p_cal_cal = softmax_rows(z_cal / temperature)
    p_test_raw = softmax_rows(z_test)
    p_test_cal = softmax_rows(z_test / temperature)

    metrics = {
        "dataset": "APTOS 2019",
        "method": "Scalar temperature scaling; T fitted by minimizing calibration-partition negative log-likelihood in log-temperature space.",
        "temperature": temperature,
        "temperature_fit": {"optimizer": "bounded one-dimensional scalar minimization", "objective": "calibration-partition multiclass negative log-likelihood", "test_used": False},
        "reliability_bins": {"method": "10 equal-width confidence bins"},
        "partition_history": {
            "calibration_partition": f"Dedicated stratified holdout carved from the former training pool (n={len(calibration)}); excluded from gradient updates and validation-based checkpoint selection for this retrained model. These images were seen by superseded checkpoints that used the former full training pool, so independence applies to the current retrain, not the full project history.",
            "model_selection_partition": f"APTOS validation (n={int((rows.split == 'validation').sum())}); used for early stopping and remains separate from calibration fitting.",
            "evaluation_partition": f"APTOS fixed test (n={len(test)}); not used for fitting or checkpoint selection, but was reported in earlier project iterations and is therefore retrospective.",
        },
        "calibration": {"uncalibrated": metric_set(y_cal, p_cal_raw), "temperature_scaled": metric_set(y_cal, p_cal_cal)},
        "test": {"uncalibrated": metric_set(y_test, p_test_raw), "temperature_scaled": metric_set(y_test, p_test_cal)},
        "interpretation": "Temperature scaling changes confidence values but preserves each image's argmax class. It does not improve classification accuracy or establish clinical reliability.",
    }
    pred = pd.DataFrame({"image_id": test_ids, "true_grade": y_test, "predicted_grade": p_test_cal.argmax(axis=1)})
    for grade in range(5):
        pred[f"raw_prob_grade_{grade}"] = p_test_raw[:, grade]
        pred[f"calibrated_prob_grade_{grade}"] = p_test_cal[:, grade]
    pred.to_csv(ROOT / "reports/calibrated_test_predictions.csv", index=False)
    (ROOT / "reports/calibration_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (ROOT / "web/calibration_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    bins_before = metrics["test"]["uncalibrated"]["reliability_bins"]
    bins_after = metrics["test"]["temperature_scaled"]["reliability_bins"]
    pd.DataFrame([
        {"bin": a["bin"], "lower": a["lower"], "upper": a["upper"],
         "count_before": a["count"], "confidence_before": a["mean_confidence"], "accuracy_before": a["accuracy"],
         "count_after": b["count"], "confidence_after": b["mean_confidence"], "accuracy_after": b["accuracy"]}
        for a, b in zip(bins_before, bins_after)
    ]).to_csv(ROOT / "reports/calibration_reliability_bins.csv", index=False)
    fig, ax = plt.subplots(figsize=(5.3, 4.5), constrained_layout=True)
    ax.plot([0, 1], [0, 1], "--", color="#777", label="Perfect calibration")
    for label, bins, color in [
        ("Before scaling", bins_before, "#8b8b8b"),
        ("After scaling", bins_after, "#b33f4b"),
    ]:
        valid = [row for row in bins if row["count"] > 0]
        ax.plot([r["mean_confidence"] for r in valid], [r["accuracy"] for r in valid],
                marker="o", linewidth=2, color=color, label=label)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean predicted confidence", ylabel="Observed accuracy",
           title="APTOS test reliability (descriptive)")
    ax.grid(alpha=0.2)
    ax.legend(frameon=False)
    fig.savefig(ROOT / "reports/calibration_reliability.png", dpi=160)
    plt.close(fig)

    summary = {
        "temperature": temperature,
        "calibration_nll_before": metrics["calibration"]["uncalibrated"]["negative_log_likelihood"],
        "calibration_nll_after": metrics["calibration"]["temperature_scaled"]["negative_log_likelihood"],
        "test_nll_before": metrics["test"]["uncalibrated"]["negative_log_likelihood"],
        "test_nll_after": metrics["test"]["temperature_scaled"]["negative_log_likelihood"],
        "test_ece_before": metrics["test"]["uncalibrated"]["expected_calibration_error_10_bins"],
        "test_ece_after": metrics["test"]["temperature_scaled"]["expected_calibration_error_10_bins"],
    }
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
