# RetinaScreen: Diabetic Retinopathy Severity Screening

**[Open the live website](https://ujwal588.github.io/Diabetic-Retinopathy-Severity-Screening/)** · [GitHub repository](https://github.com/ujwal588/Diabetic-Retinopathy-Severity-Screening)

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

The training configuration is in `configs/aptos.yaml`. The selected APTOS settings are 224-pixel inputs, ImageNet normalization, inverse-square-root weighted cross-entropy, AdamW with learning rate 0.00003 and weight decay 0.0001, seed 42, and early stopping by validation loss. These values came from the documented validation search described below. Pretrained weights are downloaded the first time unless `--no-pretrained` is passed. Training writes the checkpoint and history locally; checkpoints are intentionally excluded from Git.

The dashboard supports one-image screening, five class scores, Grad-CAM, a downloadable PDF report, held-out metrics, and the model/data notes. Uploaded images are processed in the local app session and are not saved by the dashboard.

## Compare model approaches

The Performance page includes a comparison table for the current EfficientNet-B0 image model and three alternative classifiers: logistic regression (a simple linear decision rule), an RBF support vector machine (a flexible nonlinear decision rule), and a random forest (a vote across decision trees). The alternatives use the same pooled features extracted by the trained EfficientNet-B0 and the same fixed train/test split. This isolates the effect of the decision method; it is **not** a comparison of independently trained image architectures. The held-out test split is only used for scoring, not training or model selection.

Comparison settings are selected with a low-cost randomized search: eight parameter combinations per classifier and three-fold stratified cross-validation, using Macro-F1. The alternatives use pooled features from the selected EfficientNet-B0. Important limitation: that feature extractor was trained on the full training split before CV, so fold scores are search signals rather than independent estimates. The held-out test split is untouched by tuning and is used only for final scoring.

Run the tuning and scoring script with:

```powershell
python scripts/tune_comparison_models.py
```

It saves the selected settings to `reports/comparison_hyperparameter_search.json` and test scores to `reports/model_comparison.csv` and `.json`.

Measured on the same 531 held-out images:

| Model approach | Accuracy | Macro-F1 | Quadratic weighted kappa | Referable sensitivity | Referable specificity |
|---|---:|---:|---:|---:|---:|
| EfficientNet-B0 image model | 84.0% | 0.690 | 0.892 | 91.4% | 94.4% |
| Logistic regression on shared image features | 84.4% | 0.699 | 0.906 | 93.3% | 93.8% |
| RBF support vector machine on shared image features | 84.6% | 0.699 | 0.907 | 93.8% | 94.1% |
| Random forest on shared image features | 84.0% | 0.698 | 0.900 | 92.4% | 93.8% |

The alternatives reuse features learned by EfficientNet-B0. They are different classifiers on a shared image representation, not separately trained image architectures.

## Hyperparameter and imbalance decisions

APTOS is imbalanced: the training split contains 1,258 No DR images and 127 Severe images (about a 9.9:1 ratio). We compared ordinary cross-entropy with inverse-square-root class weighting. At the original learning rate (0.0003), unweighted loss had higher validation Macro-F1 (0.651 vs. 0.642). In the saved lower-learning-rate candidates, inverse-square-root weighting at learning rate 0.00003 reached validation Macro-F1 0.676, compared with 0.658 for the matching unweighted candidate. We selected weighting together with that learning rate based on validation Macro-F1; rare classes receive more contribution to the training loss, but weighting is not guaranteed to improve every grade or metric.

The learning-rate candidates were 0.00001, 0.00003, and 0.0001; weight-decay candidates were 0.00001, 0.0001, and 0.001. Each candidate continued from the same preserved checkpoint for one epoch. The search was stepwise, not a full factorial grid across all settings. Validation Macro-F1 was the main selection measure because it weights all five grades equally; quadratic weighted kappa and accuracy were tie-breakers. The held-out test partition was not used for model selection. See `reports/hyperparameter_search.csv` and `.json` for the tested candidates and scores.

## Live website and charts

The [GitHub Pages website](https://ujwal588.github.io/Diabetic-Retinopathy-Severity-Screening/) now visualizes the four-model comparison, validation Macro-F1 candidates behind the selected loss setting, training-set class imbalance, and per-grade recall. It also shows bootstrap uncertainty intervals. The page itself is static, but its image-screening panel can call a loopback-only service that runs the trained model on your computer; GitHub Pages never receives the image or runs the model.

The website's comparison chart and table are populated from the committed model-comparison report. The Pages workflow syncs the saved report files during deployment, so publishing updated evaluation results refreshes the charts.

## Use the GitHub Pages upload with local inference

The browser page cannot start a program on your computer. Start the small local connector first, and leave its terminal window open while screening:

```powershell
python local_inference.py
```

Then open the live site, choose **Connect local model**, allow loopback access if your browser asks, select a JPEG or PNG image, and choose **Run local screening**. The page shows the predicted grade, five class scores, and the uploaded image beside its Grad-CAM heat map. **Print / save report** opens the browser print dialog; choose **Save as PDF** to keep a report.

The connector binds only to `127.0.0.1` (this computer), checks the uploaded image, and processes it in memory without writing it to disk. It requires the trained checkpoint at `artifacts/checkpoints/best_model.pt`. If the checkpoint is missing, train the model using the command above in the Train section. Use Python 3.10–3.12 and the installed PyTorch/torchvision setup described in Setup.

Chrome and Edge may ask for Loopback network permission because the public HTTPS site is connecting to a local service. The site requests this only after you click **Connect local model**. If access was denied earlier, open the site controls beside the address, set **Loopback network** to **Allow**, reload the page, and connect again. Older browsers without this permission prompt may block the connection; the local Streamlit dashboard remains available with `streamlit run app/app.py`.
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

Grad-CAM highlights image regions that influenced the selected output. It is a post-hoc visualization, not a lesion detector or clinical rationale. Output scores are uncalibrated. The five-grade model uses inverse-square-root weighted loss to address the training split imbalance, and the referable flag is derived from the predicted grade: grades 2–4 are marked referable, while grades 0–1 are marked non-referable. A real eye concern should be assessed by an eye-care professional regardless of the demo result.

## References

- APTOS 2019 Blindness Detection dataset: [Kaggle competition page](https://www.kaggle.com/competitions/aptos2019-blindness-detection).
- M. Tan and Q. V. Le, “EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks,” *Proc. ICML*, 2019, [arXiv:1905.11946](https://arxiv.org/abs/1905.11946).
- R. R. Selvaraju et al., “Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization,” *Proc. ICCV*, 2017, [arXiv:1610.02391](https://arxiv.org/abs/1610.02391).
