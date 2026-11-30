# RetinaScreen: Diabetic Retinopathy Severity Screening

An academic research prototype for five-grade diabetic retinopathy (DR) classification from retinal fundus photographs. It uses an ImageNet-initialized EfficientNet-B0 classifier, a referable-DR rule, and Grad-CAM visual attribution. It is not clinically validated and must not be used to make medical decisions.

## Dataset and split

The current trained checkpoint and reported evaluation use the **APTOS 2019 Blindness Detection** labeled training set. The local source data contains 3,662 labeled images. Exact byte-for-byte duplicates are excluded before splitting, leaving 3,534 unique images: 2,473 training, 530 validation, and 531 held-out test images. The split is stratified by grade with seed 42. The official APTOS test set has no labels, so the 531-image partition here is a held-out split of the labeled training data, not the competition's official test set.

Download the labeled APTOS training files under `data/aptos/` so the layout is:

```text
data/aptos/
├── train.csv
└── train_images/
    ├── <id_code>.png
    └── ...
```

The dataset is not included in this repository. Follow the dataset host's terms. The generated resized image cache stays local and is ignored by Git. The committed split manifest records IDs and relative cache paths so a run can be audited; run training after placing the source files locally to create or refresh that cache.

## Setup

Use Python 3.10–3.12 and install a matching PyTorch/torchvision build from the [official PyTorch installation selector](https://pytorch.org/get-started/locally/). Then install the remaining requirements:

```powershell
python -m pip install -r requirements.txt
```

## Train, evaluate, and launch the dashboard

From the repository folder:

```powershell
python -m src.pipeline train --config configs/aptos.yaml
python -m src.pipeline evaluate
streamlit run app/app.py
```

The current selected configuration uses 224-pixel inputs, inverse-square-root weighted cross-entropy, AdamW, seed 42, learning rate `0.00003`, and weight decay `0.0001`. The checkpoint was selected with the validation-only search described below. Training writes the checkpoint locally; checkpoints are intentionally excluded from Git.

The dashboard supports one-image screening, five class scores, Grad-CAM, a downloadable PDF report, held-out metrics, and the model/data notes. Uploaded images are processed in the local app session and are not saved by the dashboard.

## Hyperparameter search

We used a small, compute-conscious six-candidate search rather than a full grid. Each candidate continued from the same existing EfficientNet-B0 checkpoint for one additional epoch on the training split. We varied learning rate (0.00001, 0.00003, 0.0001, 0.0003) and weight decay (0.00001, 0.0001, 0.001). The data split, seed, image size, batch size, augmentation, and inverse-square-root class weighting were held fixed. The best candidate was chosen by validation Macro-F1, with quadratic weighted kappa and accuracy as tie-breakers. The held-out test set was not used for selection.

The selected values are learning rate `0.00003` and weight decay `0.0001`. Validation Macro-F1 was 0.676. The weight-decay variants tied on the reported validation metrics, so the original decay value was retained. On the final test partition, accuracy was 84.0% (446/531), compared with 83.6% before tuning; Macro-F1 was 69.0%, compared with 69.4%. This limited search provides a practical candidate, not proof of a global optimum. Candidate results are in `reports/hyperparameter_search.csv` and the repeatable procedure is `scripts/tune_hyperparameters.py`.

## Compare model approaches

The Performance page includes a comparison table for the current EfficientNet-B0 image model and three alternative classifiers: logistic regression (a simple linear decision rule), an RBF support vector machine (a flexible nonlinear decision rule), and a random forest (a vote across decision trees). The alternatives use the same pooled features extracted by the tuned EfficientNet-B0 and the same fixed train/test split. This isolates the effect of the decision method; it is **not** a comparison of independently trained image architectures. The held-out test split is only used for scoring, not training or model selection.

After training the baseline, create or refresh the table with:

```powershell
python scripts/compare_classifiers.py
```

The script saves `reports/model_comparison.csv` and `reports/model_comparison.json`; the dashboard reads the CSV. Model alternatives are intentionally lightweight so the comparison can run on a CPU without repeating several full image-network training runs.

Measured on the same 531 held-out images:

| Model approach | Accuracy | Macro-F1 | Quadratic weighted kappa |
|---|---:|---:|---:|
| EfficientNet-B0 image model (tuned) | 84.0% | 0.690 | 0.892 |
| Logistic regression on image features | 83.8% | 0.687 | 0.895 |
| RBF support vector machine on image features | 84.4% | 0.696 | 0.906 |
| Random forest on image features | 84.2% | 0.689 | 0.906 |

These are single-split research results. The alternative classifiers reuse features learned by the tuned model, so they should not be described as independent neural-network architectures or as a clinical benchmark.

## Current held-out results

The saved APTOS held-out partition has 531 images. Its measured results are:

| Measure | Result | 95% stratified bootstrap interval |
|---|---:|---:|
| Accuracy | 84.0% | 81.2–86.6% |
| Macro-F1 | 69.0% | 63.2–74.6% |
| Quadratic weighted kappa | 0.892 | 0.863–0.918 |
| Referable sensitivity (grades 2–4) | 91.4% | 87.6–94.8% |
| Referable specificity (grades 0–1) | 94.4% | 92.2–96.6% |

The results are from one stratified split of one dataset. They are not a head-to-head comparison with published systems, do not establish performance on other cameras or populations, and do not indicate clinical reliability. Per-grade metrics and confusion matrix are generated by evaluation. Bootstrap intervals quantify sampling uncertainty for this split only.

## Explanation and limitations

Grad-CAM highlights image regions that influenced the selected output. It is a post-hoc visualization, not a lesion detector or clinical rationale. Output scores are uncalibrated. The five-grade model is trained on imbalanced classes, and the referable flag is derived from the predicted grade: grades 2–4 are marked referable, while grades 0–1 are marked non-referable. A real eye concern should be assessed by an eye-care professional regardless of the demo result.

## References

- APTOS 2019 Blindness Detection dataset: [Kaggle competition page](https://www.kaggle.com/competitions/aptos2019-blindness-detection).
- M. Tan and Q. V. Le, “EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks,” *Proc. ICML*, 2019, [arXiv:1905.11946](https://arxiv.org/abs/1905.11946).
- R. R. Selvaraju et al., “Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization,” *Proc. ICCV*, 2017, [arXiv:1610.02391](https://arxiv.org/abs/1610.02391).
