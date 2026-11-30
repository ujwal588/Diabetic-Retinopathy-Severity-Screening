"""Compare lightweight classifiers on one shared EfficientNet-B0 image representation."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from src.pipeline import CLASSES, Fundus, load_model, manifest


def extract_features(net, frame, image_size, batch_size, device):
    loader = DataLoader(Fundus(frame, image_size, False), batch_size=batch_size, shuffle=False, num_workers=0)
    vectors, labels, cnn_predictions = [], [], []
    with torch.inference_mode():
        for images, target, _ in loader:
            x = images.to(device)
            features = net.features(x)
            pooled = net.avgpool(features).flatten(1)
            logits = net.classifier(pooled)
            vectors.append(pooled.cpu().numpy())
            labels.extend(target.numpy().tolist())
            cnn_predictions.extend(logits.argmax(1).cpu().numpy().tolist())
    return np.concatenate(vectors), np.asarray(labels), np.asarray(cnn_predictions)


def score_row(name, method, y_true, y_pred):
    truth_referable = y_true >= 2
    pred_referable = y_pred >= 2
    tp = int(np.sum(truth_referable & pred_referable))
    fn = int(np.sum(truth_referable & ~pred_referable))
    tn = int(np.sum(~truth_referable & ~pred_referable))
    fp = int(np.sum(~truth_referable & pred_referable))
    return {
        "Model": name,
        "Approach": method,
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Macro-F1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "Quadratic weighted kappa": float(cohen_kappa_score(y_true, y_pred, weights="quadratic")),
        "Referable sensitivity": tp / (tp + fn) if tp + fn else None,
        "Referable specificity": tn / (tn + fp) if tn + fp else None,
        "Test images": int(len(y_true)),
    }


def main():
    checkpoint = ROOT / "artifacts" / "checkpoints" / "best_model.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Train the baseline first; checkpoint is missing: {checkpoint}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net, ck = load_model(checkpoint, device)
    cfg = ck["config"]
    rows = manifest(float(cfg["validation_fraction"]), int(ck["seed"]), save=False, cfg=cfg)
    train_rows = rows.loc[rows.split == "train"].reset_index(drop=True)
    test_rows = rows.loc[rows.split == "test"].reset_index(drop=True)
    if train_rows.empty or test_rows.empty:
        raise ValueError("The saved dataset split must contain both training and test images")

    print(f"Extracting shared image features: train={len(train_rows)}, test={len(test_rows)}")
    x_train, y_train, _ = extract_features(net, train_rows, int(cfg["image_size"]), int(cfg["batch_size"]), device)
    x_test, y_test, cnn_predictions = extract_features(net, test_rows, int(cfg["image_size"]), int(cfg["batch_size"]), device)
    results = [score_row("EfficientNet-B0", "Fine-tuned end-to-end image model", y_test, cnn_predictions)]
    candidates = [
        ("Logistic regression", "Balanced linear classifier on shared image features", make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000, random_state=int(ck["seed"]))),),
        ("RBF support vector machine", "Balanced nonlinear classifier on shared image features", make_pipeline(StandardScaler(), SVC(kernel="rbf", C=2.0, class_weight="balanced")),),
        ("Random forest", "Balanced ensemble of decision trees on shared image features", RandomForestClassifier(n_estimators=300, min_samples_leaf=2, class_weight="balanced_subsample", n_jobs=-1, random_state=int(ck["seed"]))),
    ]
    for name, method, estimator in candidates:
        print(f"Fitting {name}…")
        estimator.fit(x_train, y_train)
        predictions = estimator.predict(x_test)
        results.append(score_row(name, method, y_test, predictions))

    output = ROOT / "reports" / "model_comparison.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    result_frame = pd.DataFrame(results)
    result_frame.to_csv(output, index=False, float_format="%.6f")
    metadata = {
        "dataset": "APTOS 2019",
        "split": "same fixed, deduplicated held-out test partition",
        "seed": int(ck["seed"]),
        "train_images": int(len(train_rows)),
        "test_images": int(len(test_rows)),
        "feature_source": "EfficientNet-B0 pooled features from the tuned checkpoint",
        "selection": "No model or threshold was selected using the held-out test results",
    }
    (ROOT / "reports" / "model_comparison.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(result_frame.to_string(index=False, formatters={c: (lambda x: f"{x:.3f}") for c in result_frame.select_dtypes(include="number").columns if c != "Test images"}))
    print(f"Saved comparison: {output}")


if __name__ == "__main__":
    main()


