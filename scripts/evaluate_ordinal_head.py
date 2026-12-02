"""Evaluate a cumulative ordinal classifier on real APTOS images.

This is a frozen-EfficientNet feature-head experiment, not a new CNN architecture.
The ordinal head models P(grade > k) for k=0..3 with ordered thresholds so its
five derived class probabilities are nonnegative and sum to one.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, classification_report, cohen_kappa_score, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pipeline import CLASSES, load_model, manifest
from scripts.compare_classifiers import extract_features


def inv_softplus(value):
    return np.log(np.expm1(value))


class CumulativeOrdinalHead:
    def __init__(self, regularization, class_counts, seed=42):
        self.regularization = float(regularization)
        self.class_counts = np.asarray(class_counts, dtype=np.float64)
        self.seed = int(seed)

    def fit(self, x, y):
        torch.set_num_threads(min(4, torch.get_num_threads()))
        X = torch.as_tensor(np.asarray(x), dtype=torch.float64)
        labels = torch.as_tensor(np.asarray(y), dtype=torch.long)
        n, width = X.shape
        cumulative_rates = np.asarray([(np.asarray(y) > k).mean() for k in range(4)])
        initial_thresholds = -np.log(cumulative_rates / (1.0 - cumulative_rates))
        gaps = np.maximum(np.diff(initial_thresholds), 1e-4)
        self.w = torch.nn.Parameter(torch.zeros(width, dtype=torch.float64))
        self.t0 = torch.nn.Parameter(torch.tensor(initial_thresholds[0], dtype=torch.float64))
        self.raw_gaps = torch.nn.Parameter(torch.as_tensor(inv_softplus(gaps), dtype=torch.float64))
        # Same inverse-square-root class weighting rule used by the selected CNN.
        weights = np.sqrt(self.class_counts.sum() / self.class_counts)
        weights = weights / weights.mean()
        sample_weights = torch.as_tensor(weights[np.asarray(y)], dtype=torch.float64)
        targets = (labels[:, None] > torch.arange(4)[None, :]).to(torch.float64)
        optimizer = torch.optim.LBFGS(
            [self.w, self.t0, self.raw_gaps], lr=0.8, max_iter=250,
            tolerance_grad=1e-8, tolerance_change=1e-11, line_search_fn="strong_wolfe",
        )

        def closure():
            optimizer.zero_grad(set_to_none=True)
            gaps_now = F.softplus(self.raw_gaps) + 1e-6
            thresholds = torch.cat([self.t0[None], self.t0 + torch.cumsum(gaps_now, dim=0)])
            logits = X @ self.w[:, None] - thresholds[None, :]
            per_image_loss = F.binary_cross_entropy_with_logits(logits, targets, reduction="none").mean(dim=1)
            loss = (per_image_loss * sample_weights).sum() / sample_weights.sum()
            loss = loss + 0.5 * self.regularization * self.w.square().sum()
            loss.backward()
            return loss

        optimizer.step(closure)
        self.final_loss = float(closure().detach())
        self.iterations = int(optimizer.state[self.w]["n_iter"])
        return self

    def predict_proba(self, x):
        X = torch.as_tensor(np.asarray(x), dtype=torch.float64)
        with torch.no_grad():
            gaps_now = F.softplus(self.raw_gaps) + 1e-6
            thresholds = torch.cat([self.t0[None], self.t0 + torch.cumsum(gaps_now, dim=0)])
            q = torch.sigmoid(X @ self.w[:, None] - thresholds[None, :]).numpy()
        p = np.column_stack([1.0 - q[:, 0], q[:, 0] - q[:, 1], q[:, 1] - q[:, 2], q[:, 2] - q[:, 3], q[:, 3]])
        p = np.clip(p, 1e-12, None)
        return p / p.sum(axis=1, keepdims=True)


def scores(y, p):
    pred = np.argmax(p, axis=1)
    rep = classification_report(y, pred, labels=np.arange(5), target_names=CLASSES, output_dict=True, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, labels=np.arange(5), average="macro", zero_division=0)),
        "quadratic_weighted_kappa": float(cohen_kappa_score(y, pred, labels=np.arange(5), weights="quadratic")),
        "per_class": {name: {"precision": rep[name]["precision"], "recall": rep[name]["recall"], "f1": rep[name]["f1-score"], "support": int(rep[name]["support"])} for name in CLASSES},
        "confusion_matrix": confusion_matrix(y, pred, labels=np.arange(5)).tolist(),
        "predictions": pred,
    }


def main():
    checkpoint = ROOT / "artifacts/checkpoints/best_model.pt"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    net, ck = load_model(checkpoint, device)
    net.eval()
    cfg = ck["config"]
    rows = manifest(float(cfg["validation_fraction"]), int(ck["seed"]), save=False, cfg=cfg)
    frames = {name: rows.loc[rows.split == name].reset_index(drop=True) for name in ("train", "validation", "test")}
    print("Extracting fixed EfficientNet features for the real APTOS partitions…", flush=True)
    features = {}
    labels = {}
    cnn_predictions = {}
    for name, frame in frames.items():
        features[name], labels[name], cnn_predictions[name] = extract_features(
            net, frame, int(cfg["image_size"]), int(cfg["batch_size"]), device, cfg.get("image_geometry", "stretch")
        )
    scaler = StandardScaler().fit(features["train"])
    xs = {name: scaler.transform(value) for name, value in features.items()}
    counts = np.bincount(labels["train"], minlength=5)
    lambdas = [0.001, 0.01, 0.1, 1.0]
    trials = []
    for strength in lambdas:
        head = CumulativeOrdinalHead(strength, counts, ck["seed"]).fit(xs["train"], labels["train"])
        p = head.predict_proba(xs["validation"])
        m = scores(labels["validation"], p)
        trials.append({
            "l2_strength": strength,
            "validation_accuracy": m["accuracy"],
            "validation_macro_f1": m["macro_f1"],
            "validation_qwk": m["quadratic_weighted_kappa"],
            "optimizer_iterations": head.iterations,
            "final_weighted_loss": head.final_loss,
        })
        print(f"L2={strength:g}: validation Macro-F1={m['macro_f1']:.4f}, QWK={m['quadratic_weighted_kappa']:.4f}", flush=True)
    winner = max(trials, key=lambda r: (r["validation_macro_f1"], r["validation_qwk"], r["validation_accuracy"]))
    train_val_features = np.concatenate([features["train"], features["validation"]])
    train_val_labels = np.concatenate([labels["train"], labels["validation"]])
    refit_counts = np.bincount(train_val_labels, minlength=5)
    refit_scaler = StandardScaler().fit(train_val_features)
    selected = CumulativeOrdinalHead(winner["l2_strength"], refit_counts, ck["seed"]).fit(
        refit_scaler.transform(train_val_features), train_val_labels
    )
    test_probabilities = selected.predict_proba(refit_scaler.transform(features["test"]))
    test = scores(labels["test"], test_probabilities)
    baseline = json.loads((ROOT / "reports/test_metrics.json").read_text(encoding="utf-8"))
    baseline_pred = cnn_predictions["test"]
    baseline_record = {
        "model": "EfficientNet-B0 softmax baseline",
        "accuracy": float(accuracy_score(labels["test"], baseline_pred)),
        "macro_f1": float(f1_score(labels["test"], baseline_pred, labels=np.arange(5), average="macro", zero_division=0)),
        "quadratic_weighted_kappa": float(cohen_kappa_score(labels["test"], baseline_pred, labels=np.arange(5), weights="quadratic")),
    }
    ordinal_record = {
        "model": "Cumulative ordinal logistic head",
        "accuracy": test["accuracy"],
        "macro_f1": test["macro_f1"],
        "quadratic_weighted_kappa": test["quadratic_weighted_kappa"],
    }
    output = {
        "dataset": "APTOS 2019",
        "method": "Cumulative-link ordinal logistic head on standardized pooled features from the selected EfficientNet-B0; four ordered thresholds model P(grade > k); inverse-square-root class weights match the CNN loss rule.",
        "split_sizes": {"train": int(len(frames["train"])), "calibration": int((rows.split == "calibration").sum()), "validation": int(len(frames["validation"])), "test": int(len(frames["test"]))},
        "class_counts_training": counts.tolist(),
        "class_counts_final_refit": refit_counts.tolist(),
        "regularization_candidates": lambdas,
        "selection_metric": "Validation Macro-F1; tie-break QWK then accuracy.",
        "selected_l2_strength": winner["l2_strength"],
        "validation_trials": trials,
        "test_metrics": test,
        "comparison": [baseline_record, ordinal_record],
        "test_split_history_note": "The existing fixed test partition was reported in earlier project iterations; this result is descriptive and was not used to select the ordinal penalty.",
        "test_used_for_selection": False,
        "interpretation": "This tests an ordinal output formulation on a shared learned representation. It is not a separately ordinally trained CNN and should not replace the live Grad-CAM model without a separate end-to-end experiment.",
    }

    pd.DataFrame([{k: row[k] for k in ("model", "accuracy", "macro_f1", "quadratic_weighted_kappa")} for row in output["comparison"]]).to_csv(
        ROOT / "reports/ordinal_head_comparison.csv", index=False, float_format="%.6f"
    )
    y_pred = test["predictions"]
    pred_out = pd.DataFrame({"image_id": frames["test"].image_id, "true_grade": labels["test"], "EfficientNet-B0": baseline_pred, "Ordinal head": y_pred})
    for i in range(5):
        pred_out[f"ordinal_prob_grade_{i}"] = test_probabilities[:, i]
    pred_out.to_csv(ROOT / "reports/ordinal_head_predictions.csv", index=False)
    del output["test_metrics"]["predictions"]
    (ROOT / "reports/ordinal_head_comparison.json").write_text(json.dumps(output, indent=2), encoding="utf-8")

    print(pd.DataFrame(output["comparison"]).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
