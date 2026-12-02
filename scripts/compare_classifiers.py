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


def extract_features(net, frame, image_size, batch_size, device, geometry="stretch"):
    loader = DataLoader(Fundus(frame, image_size, False, geometry), batch_size=batch_size, shuffle=False, num_workers=0)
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
    # Keep the historical command usable while applying the documented tuning procedure.
    from tune_comparison_models import main as tune_and_score
    tune_and_score()


if __name__ == "__main__":
    main()
