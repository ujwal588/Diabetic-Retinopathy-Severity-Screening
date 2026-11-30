"""Tune small classifiers on EfficientNet features, then score the held-out test split once."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import loguniform
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.pipeline import Fundus, load_model, manifest
from scripts.compare_classifiers import score_row, extract_features


def main():
    checkpoint = ROOT / "artifacts/checkpoints/best_model.pt"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(min(4, torch.get_num_threads()))
    net, ck = load_model(checkpoint, device)
    cfg = ck["config"]
    rows = manifest(float(cfg["validation_fraction"]), int(ck["seed"]), save=False, cfg=cfg)
    train = rows.loc[rows.split == "train"].reset_index(drop=True)
    test = rows.loc[rows.split == "test"].reset_index(drop=True)
    print(f"Extracting features: train={len(train)}, held-out test={len(test)}", flush=True)
    x_train, y_train, _ = extract_features(net, train, int(cfg["image_size"]), int(cfg["batch_size"]), device)
    x_test, y_test, cnn_pred = extract_features(net, test, int(cfg["image_size"]), int(cfg["batch_size"]), device)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=int(ck["seed"]))
    searches = {
        "Logistic regression": (make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000, random_state=int(ck["seed"]))), {"logisticregression__C": loguniform(0.05, 20)}),
        "RBF support vector machine": (make_pipeline(StandardScaler(), SVC(kernel="rbf", class_weight="balanced")), {"svc__C": loguniform(0.25, 16), "svc__gamma": ["scale", 1e-4, 1e-3, 1e-2]}),
        "Random forest": (RandomForestClassifier(class_weight="balanced_subsample", n_jobs=-1, random_state=int(ck["seed"])), {"n_estimators": [200, 300, 400], "min_samples_leaf": [1, 2, 4], "max_features": ["sqrt", 0.5]}),
    }
    records, estimators = {}, []
    for name, (estimator, params) in searches.items():
        print(f"Tuning {name}: 8 settings, 3-fold CV on training data…", flush=True)
        search = RandomizedSearchCV(estimator, params, n_iter=8, scoring="f1_macro", cv=cv, random_state=int(ck["seed"]), n_jobs=1, refit=True, return_train_score=False)
        search.fit(x_train, y_train)
        records[name] = {"best_parameters": search.best_params_, "best_cv_macro_f1": float(search.best_score_), "cv_folds": 3, "trials": 8}
        estimators.append((name, search.best_estimator_))
    rows_out = [score_row("EfficientNet-B0", "Fine-tuned end-to-end image model", y_test, cnn_pred)]
    for name, model in estimators:
        rows_out.append(score_row(name, "Tuned on training data with 3-fold stratified CV; shared EfficientNet features", y_test, model.predict(x_test)))
    report = {"dataset": "APTOS 2019", "feature_source": "pooled features from selected EfficientNet-B0 checkpoint", "training_images": int(len(train)), "held_out_test_images": int(len(test)), "procedure": "RandomizedSearchCV; 8 sampled settings per classifier; 3-fold stratified CV; macro-F1 selection; each best estimator refit on all training features", "held_out_test_used_for_tuning": False, "classifiers": records}
    (ROOT / "reports/comparison_hyperparameter_search.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    table = pd.DataFrame(rows_out)
    table.to_csv(ROOT / "reports/model_comparison.csv", index=False, float_format="%.6f")
    (ROOT / "reports/model_comparison.json").write_text(json.dumps({**report, "test_metrics": rows_out}, indent=2), encoding="utf-8")
    print(table.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
