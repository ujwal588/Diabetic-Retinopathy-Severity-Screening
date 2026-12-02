# RetinaScreen: Diabetic Retinopathy Severity Screening

**[Open the live website](https://ujwal588.github.io/Diabetic-Retinopathy-Severity-Screening/)** · [GitHub repository](https://github.com/ujwal588/Diabetic-Retinopathy-Severity-Screening) · [Research paper (PDF)](reports/RetinaScreen_APTOS_IEEE_Research_Report_Final.pdf)

An academic research prototype for five-grade diabetic retinopathy (DR) classification from retinal fundus photographs. It uses an ImageNet-initialized EfficientNet-B0 classifier, a referable-DR rule, and two post-hoc image sensitivity views: Grad-CAM and occlusion. It is not clinically validated and must not be used to make medical decisions.

## Dataset and split

The active model and evaluation use the **APTOS 2019 Blindness Detection** labeled training set. The primary EfficientNet-B0 checkpoint is fully trained from ImageNet initialization using letterboxed images: each full image is fit inside a 224 × 224 square without cropping or changing its proportions, with black padding around it. No synthetic images were used. The active model uses separate train, calibration, validation, and test groups; the older stretch baseline predates this calibration holdout.

| APTOS split | Preprocessing | Accuracy | Macro-F1 | QWK |
|---|---|---:|---:|---:|
| Validation (n=530) | Stretch | 83.4% | 0.664 | 0.892 |
| Validation (n=530) | Letterbox · earlier run | 80.6% | 0.636 | 0.868 |
| Test (n=531) | Stretch · earlier run | 84.0% | 0.690 | 0.892 |
| Test (n=531) | Active letterbox retrain with calibration holdout | 79.8% | 0.641 | 0.853 |

The old stretch-versus-letterbox comparison is historical. The active letterbox model was retrained after reserving 495 of the former training images for separate calibration, which reduced the gradient-training pool; its 79.8% test accuracy is not a direct comparison with the earlier stretch run. The calibration images were previously in the superseded model's training pool, and the fixed test partition appeared in earlier project reports; all current scores are retrospective. Full details are in `reports/letterbox_full_comparison.json`; the separately saved checkpoint is `artifacts/checkpoints/best_model_letterbox_full.pt` (local model files are not committed).

Place the labeled APTOS training files under `data/aptos/` so the layout is:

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

The dashboard supports one-image screening, five class scores, Grad-CAM, an occlusion sensitivity check, a downloadable PDF report, held-out metrics, and the model/data notes. Uploaded images are processed in the local app session and are not saved by the dashboard.

## Compare model approaches

The site shows a historical stretch-versus-letterbox comparison and labels it as an earlier experiment. The website compares the image classifier with logistic regression, an RBF support vector machine (SVM), and a random forest. The separate ordinal-head experiment is saved in reports/ordinal_head_comparison.json. These alternatives use pooled features from the same letterbox EfficientNet checkpoint; they are not independent image architectures. The ordinal head adds ordered thresholds for grades 0–4.

The previous comparison used cross-validation after extracting features with a backbone trained on the entire training split. That allowed fold-validation information to influence the shared representation. The replacement procedure extracts features from a backbone trained on the APTOS training partition, chooses each classifier’s parameters from a fixed grid using the existing validation partition, then refits the selected head on train plus validation features. The test data are not used for these parameter choices. The fixed test split has appeared in earlier project reports, so the refreshed test scores are descriptive rather than a new untouched benchmark.

Validation grids were deliberately small and deterministic:

- Logistic regression: <code>C = [0.03, 0.1, 0.3, 1.0]</code>; selected <code>C = 0.3</code>.
- RBF SVM: <code>C = [0.5, 1, 2, 4]</code>, <code>gamma = [0.0003, 0.001, 0.003]</code>; selected <code>C = 1</code>, <code>gamma = 0.001</code>.
- Random forest: <code>n_estimators = [200, 400]</code>, <code>min_samples_leaf = [2, 4, 8]</code>, <code>max_features = sqrt</code>; selected 400 trees and leaf size 4.
- Ordinal head: L2 strengths <code>[0.001, 0.01, 0.1, 1.0]</code>; selected <code>0.01</code> by validation Macro-F1, with QWK and accuracy tie-breaks.

Reproduce the experiments:

<pre><code>python scripts/tune_comparison_models.py
python scripts/evaluate_ordinal_head.py</code></pre>

They save the selected parameters, validation scores, predictions, and comparison results under reports/.

Measured on the same 531-image APTOS test partition:

| Model approach | Accuracy | Macro-F1 | Quadratic weighted kappa | Referable sensitivity | Referable specificity |
|---|---:|---:|---:|---:|---:|
| EfficientNet-B0 (active letterbox image classifier) | 79.8% | 0.641 | 0.853 | 86.7% | 93.1% |
| Logistic regression on shared image features | 79.5% | 0.633 | 0.854 | 89.0% | 93.1% |
| RBF SVM on shared image features | 80.0% | 0.648 | 0.871 | 85.2% | 94.1% |
| Random forest on shared image features | 81.4% | 0.635 | 0.865 | 90.5% | 93.5% |
| Cumulative ordinal head on shared image features | 77.8% | 0.547 | 0.881 | 86.7% | 93.8% |

The RBF SVM has the highest Macro-F1 among the alternative feature heads (0.648 vs. 0.641 for the image model). The image model remains active because it predicts directly from pixels and supports both image-level sensitivity maps; this is a functionality choice, not a claim that it has the best score on every measure. The ordinal result is a feature-head experiment, not a separately ordinally trained CNN; its validation Macro-F1 was below the image classifier.

## Hyperparameter and imbalance decisions

APTOS is imbalanced: the active training split contains 1,006 No DR images and 102 Severe images (about a 9.9:1 ratio). We compared ordinary cross-entropy with inverse-square-root class weighting. At the original learning rate (0.0003), unweighted loss had higher validation Macro-F1 (0.651 vs. 0.642). In the saved lower-learning-rate candidates, inverse-square-root weighting at learning rate 0.00003 reached validation Macro-F1 0.676, compared with 0.658 for the matching unweighted candidate. We selected weighting together with that learning rate based on validation Macro-F1; rare classes receive more contribution to the training loss, but weighting is not guaranteed to improve every grade or metric.

The learning-rate candidates were 0.00001, 0.00003, and 0.0001; weight-decay candidates were 0.00001, 0.0001, and 0.001. Each candidate continued from the same preserved checkpoint for one epoch. The search was stepwise, not a full factorial grid across all settings. Validation Macro-F1 was the main selection measure because it weights all five grades equally; quadratic weighted kappa and accuracy were tie-breakers. The held-out test partition was not used for model selection. See `reports/hyperparameter_search.csv` and `.json` for the tested candidates and scores.

## Live website and charts

The [GitHub Pages website](https://ujwal588.github.io/Diabetic-Retinopathy-Severity-Screening/) shows the active letterbox model and its stretch-resize comparison, alongside a four-approach classifier comparison, validation Macro-F1 candidates, updated training-set class imbalance, per-grade recall, a five-grade confusion matrix, and a reliability diagram for temperature scaling. It also shows bootstrap uncertainty intervals. The page itself is static, but its image-screening panel can call a loopback-only service that runs the trained model on your computer; GitHub Pages never receives the image or runs the model.

The website reads the five-grade matrix and bootstrap intervals from saved report files; the Pages workflow syncs these files from reports/ during deployment.

## Use the GitHub Pages upload with local inference

The browser page cannot start a program on your computer. Start the small local connector first, and leave its terminal window open while screening:

```powershell
python local_inference.py
```

Then open the live site, choose **Connect local model**, allow loopback access if your browser asks, select a JPEG or PNG image, and choose **Run local screening**. The page shows the predicted grade, five class scores, and the uploaded image beside Grad-CAM and occlusion sensitivity maps. **Print / save report** opens the browser print dialog; choose **Save as PDF** to keep a report.

The connector binds only to `127.0.0.1` (this computer), checks the uploaded image, and processes it in memory without writing it to disk. It requires the active letterbox checkpoint at `artifacts/checkpoints/best_model.pt` (the full letterbox training output is also retained as `best_model_letterbox_full.pt` locally). If the checkpoint is missing, train the model using the command above in the Train section. Use Python 3.10–3.12 and the installed PyTorch/torchvision setup described in Setup.

Chrome and Edge may ask for Loopback network permission because the public HTTPS site is connecting to a local service. The site requests this only after you click **Connect local model**. If access was denied earlier, open the site controls beside the address, set **Loopback network** to **Allow**, reload the page, and connect again. Older browsers without this permission prompt may block the connection; the local Streamlit dashboard remains available with `streamlit run app/app.py`.
## Probability calibration

The project applies one-parameter temperature scaling to the five image scores. The temperature is fitted by minimizing negative log-likelihood on a dedicated, stratified calibration holdout (20% of the former training pool; approximately 495 real images). These examples are excluded from the active model's weight updates and validation-based checkpoint selection. They were part of the former full-training pool, so independence applies to the current retrained checkpoint, not to the entire history of the project. Model selection uses the separate validation partition, and the fixed test partition is scored only after the temperature is set. The test partition also appeared in earlier project reports, so results are retrospective rather than a new confirmatory benchmark.

Temperature scaling changes confidence values but preserves the predicted grade. Here T=0.899; test NLL changed 0.543→0.540, Brier 0.279→0.278, and 10-bin ECE 0.048→0.027. Full scores are in reports/calibration_metrics.json; reproduce with python scripts/calibrate_scores.py.

## Current held-out results

The fixed APTOS held-out partition has 531 images. Its measured results from the calibration-independent retrain are:

| Measure | Result | 95% stratified bootstrap interval |
|---|---:|---:|
| Accuracy | 79.8% | 76.8–82.9% |
| Macro-F1 | 64.1% | 58.3–69.5% |
| Quadratic weighted kappa | 0.853 | 0.820–0.884 |
| Referable sensitivity (grades 2–4) | 86.7% | 81.9–91.0% |
| Referable specificity (grades 0–1) | 93.1% | 90.7–95.6% |

The results are from one stratified split of one dataset, and this fixed test partition was reported in prior project iterations. They are not a head-to-head comparison with published systems, do not establish performance on other cameras or populations, and do not indicate clinical reliability. Per-grade metrics and a five-grade confusion matrix are generated by evaluation and displayed on the website. Bootstrap intervals quantify sampling uncertainty for this split only.

## Explanation and limitations

Grad-CAM highlights regions with gradient influence on the selected output. Occlusion sensitivity masks overlapping 32 × 32 regions with the normalized image mean and measures the selected score drop. This gives a second, perturbation-based view; it is slower and does not represent lesion evidence or clinical rationale. Temperature scaling is fitted on a dedicated holdout excluded from training and checkpoint selection. An independent external test is not claimed: the IDRiD official test set was used in earlier project scoring and comparisons. The five-grade model uses inverse-square-root weighted loss to address the training split imbalance, and the referable flag is derived from the predicted grade: grades 2–4 are marked referable, while grades 0–1 are marked non-referable. A real eye concern should be assessed by an eye-care professional regardless of the demo result.

## References

- APTOS 2019 Blindness Detection dataset: [Kaggle competition page](https://www.kaggle.com/competitions/aptos2019-blindness-detection).
- M. Tan and Q. V. Le, “EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks,” *Proc. ICML*, 2019, [arXiv:1905.11946](https://arxiv.org/abs/1905.11946).
- R. R. Selvaraju et al., “Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization,” *Proc. ICCV*, 2017, [arXiv:1610.02391](https://arxiv.org/abs/1610.02391).
- W. Cao, V. Mirjalili, and S. Raschka, “Rank consistent ordinal regression for neural networks with application to age estimation,” *Pattern Recognition Letters*, vol. 140, pp. 325–331, 2020, [arXiv:1901.07884](https://arxiv.org/abs/1901.07884).
- C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, “On Calibration of Modern Neural Networks,” *Proc. ICML*, PMLR, vol. 70, pp. 1321–1330, 2017, [PMLR](https://proceedings.mlr.press/v70/guo17a.html).
