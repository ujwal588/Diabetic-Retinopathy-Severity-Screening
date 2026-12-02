"""Select comparison classifiers on validation data, refit, then report one test score pass.

The EfficientNet feature extractor is trained on APTOS train only. Classifier settings
are selected by a small, fixed, documented grid on validation; no test data enters
selection. The pre-existing APTOS test split has appeared in earlier project reports,
so refreshed scores are descriptive rather than a new confirmatory benchmark.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import ParameterGrid
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pipeline import load_model, manifest
from scripts.compare_classifiers import extract_features, score_row


def metric_bundle(y_true, y_pred):
    from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
    return {
        "validation_macro_f1": float(f1_score(y_true, y_pred, labels=np.arange(5), average="macro", zero_division=0)),
        "validation_qwk": float(cohen_kappa_score(y_true, y_pred, labels=np.arange(5), weights="quadratic")),
        "validation_accuracy": float(accuracy_score(y_true, y_pred)),
    }


def select_grid(name, estimator, grid, x_train, y_train, x_val, y_val):
    tested = []
    for params in ParameterGrid(grid):
        candidate = clone(estimator).set_params(**params)
        candidate.fit(x_train, y_train)
        scores = metric_bundle(y_val, candidate.predict(x_val))
        tested.append({"parameters": params, **scores})
    # Predeclared selection: equal-class Macro-F1, then ordinal agreement, then accuracy.
    winner = max(tested, key=lambda row: (
        row["validation_macro_f1"], row["validation_qwk"], row["validation_accuracy"]
    ))
    return winner, tested


def main():
    checkpoint = ROOT / "artifacts/checkpoints/best_model.pt"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    net, ck = load_model(checkpoint, device)
    net.eval()
    cfg = ck["config"]
    rows = manifest(float(cfg["validation_fraction"]), int(ck["seed"]), save=False, cfg=cfg)
    train = rows.loc[rows.split == "train"].reset_index(drop=True)
    val = rows.loc[rows.split == "validation"].reset_index(drop=True)
    test = rows.loc[rows.split == "test"].reset_index(drop=True)
    size, batch = int(cfg["image_size"]), int(cfg["batch_size"])
    print(f"Extracting the fixed checkpoint features: train={len(train)}, validation={len(val)}, test={len(test)}", flush=True)
    x_train, y_train, _ = extract_features(net, train, size, batch, device, cfg.get("image_geometry", "stretch"))
    x_val, y_val, _ = extract_features(net, val, size, batch, device, cfg.get("image_geometry", "stretch"))
    x_test, y_test, cnn_pred = extract_features(net, test, size, batch, device, cfg.get("image_geometry", "stretch"))

    seed = int(ck["seed"])
    searches = {
        "Logistic regression": (
            make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=3000, random_state=seed)),
            {"logisticregression__C": [0.03, 0.1, 0.3, 1.0]},
            "C spans a compact log-scale around the prior selected value; class weights address APTOS imbalance.",
        ),
        "RBF support vector machine": (
            make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced")),
            {"svc__C": [0.5, 1.0, 2.0, 4.0], "svc__gamma": [0.0003, 0.001, 0.003]},
            "C and gamma bracket the previous setting; gamma values are centered near 1/1280 for standardized 1280-D features.",
        ),
        "Random forest": (
            RandomForestClassifier(class_weight="balanced_subsample", max_features="sqrt", n_jobs=-1, random_state=seed),
            {"n_estimators": [200, 400], "min_samples_leaf": [2, 4, 8]},
            "Tree count checks stability at moderate cost; leaf sizes limit fitting small rare-grade groups; sqrt features is fixed.",
        ),
    }
    records, selected = {}, {}
    for name, (estimator, grid, rationale) in searches.items():
        print(f"Selecting {name} on validation only ({len(list(ParameterGrid(grid)))} fixed settings)…", flush=True)
        winner, trials = select_grid(name, estimator, grid, x_train, y_train, x_val, y_val)
        records[name] = {
            "selected_parameters": winner["parameters"],
            "selection_metric": "validation Macro-F1; tie-break QWK then accuracy",
            "selected_validation_metrics": {k: winner[k] for k in ("validation_macro_f1", "validation_qwk", "validation_accuracy")},
            "grid_rationale": rationale,
            "tested_settings": trials,
        }
        selected[name] = clone(estimator).set_params(**winner["parameters"])
        selected[name].fit(np.concatenate([x_train, x_val]), np.concatenate([y_train, y_val]))
    rows_out = [score_row("EfficientNet-B0", "Fine-tuned end-to-end image model", y_test, cnn_pred)]
    predictions = pd.DataFrame({"image_id": test.image_id.to_numpy(), "true_grade": y_test, "EfficientNet-B0": cnn_pred})
    for name, model in selected.items():
        pred = model.predict(x_test)
        rows_out.append(score_row(name, "Validation-grid selected; refit on train + validation EfficientNet features", y_test, pred))
        predictions[name] = pred

    report = {
        "dataset": "APTOS 2019",
        "split_sizes": {"train": int(len(train)), "calibration": int((rows.split == "calibration").sum()), "validation": int(len(val)), "test": int(len(test))},
        "feature_source": "pooled features from the active EfficientNet-B0 checkpoint; its weights were trained on the APTOS train split",
        "image_geometry": cfg.get("image_geometry", "stretch"),
        "selection_procedure": "Fixed deterministic grids; validation Macro-F1 selection with QWK then accuracy tie-breaks; selected heads refit on train+validation features; test scored only after choices were fixed.",
        "test_split_history_note": "This fixed test partition was already reported in earlier project iterations. These refreshed scores are descriptive, not a newly untouched confirmatory estimate.",
        "held_out_test_used_for_selection": False,
        "random_state": seed,
        "classifiers": records,
        "test_metrics": rows_out,
    }
    (ROOT / "reports/comparison_hyperparameter_search.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    table = pd.DataFrame(rows_out)
    table.to_csv(ROOT / "reports/model_comparison.csv", index=False, float_format="%.6f")
    (ROOT / "reports/model_comparison.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    predictions.to_csv(ROOT / "reports/model_comparison_predictions.csv", index=False)
    print(table.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
