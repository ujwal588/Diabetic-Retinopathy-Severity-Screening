# RetinaScreen: Diabetic Retinopathy Severity Screening

**[Open the live website](https://ujwal588.github.io/Diabetic-Retinopathy-Severity-Screening/)** · [GitHub repository](https://github.com/ujwal588/Diabetic-Retinopathy-Severity-Screening) · [Research paper (PDF)](reports/RetinaScreen_APTOS_IEEE_Research_Report_Final.pdf)

An academic research prototype for five-grade diabetic retinopathy (DR) classification from retinal fundus photographs. It uses an ImageNet-initialized EfficientNet-B0 classifier, a referable-DR rule, and Grad-CAM visual attribution. It is not clinically validated and must not be used to make medical decisions.

## Dataset and split

The current trained checkpoint and reported evaluation use the **APTOS 2019 Blindness Detection** labeled training set. Letterbox preprocessing is available as a separate training option: it preserves each image’s proportions, fits the full image inside a 224 × 224 square, and pads unused space with black. The original stretch-trained checkpoint remains the default until a letterbox checkpoint is trained and evaluated. I tested a real-data letterbox adaptation by keeping EfficientNet’s image features fixed and selecting a weighted logistic-regression output layer on validation Macro-F1 (QWK and accuracy break ties). On the 530-image validation split, this version scored 81.7% accuracy, 0.662 Macro-F1, and 0.866 QWK; the current model scored 83.4%, 0.664, and 0.892. Because QWK and accuracy fell, the letterbox checkpoint is experimental and is not the default. Recreate it with `python -m scripts.adapt_letterbox_head --data-dir "data/aptos"`; the saved checkpoint and detailed candidate results are local artifacts under `artifacts/checkpoints/` and `reports/letterbox_head_adaptation.json`. The local source data contains 3,662 labeled images. Exact byte-for-byte duplicates are excluded before splitting, leaving 3,534 unique images: 2,473 training, 530 validation, and 531 held-out test images. The split is stratified by grade with seed 42. The official APTOS test set has no labels, so the 531-image partition here is a held-out split of the labeled training data, not the competition's official test set.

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

The Performance page compares EfficientNet-B0 with logistic regression, an RBF support vector machine (SVM), a random forest, and a cumulative ordinal logistic head. All four alternative heads use pooled features from the same EfficientNet checkpoint; they are not independently trained image architectures. The ordinal head adds ordered thresholds for grades 0–4.

The previous comparison used cross-validation after extracting features with a backbone trained on the entire training split. That allowed fold-validation information to influence the shared representation. The replacement procedure extracts features from a backbone trained on the APTOS training partition, chooses each classifier’s parameters from a fixed grid using the existing validation partition, then refits the selected head on train plus validation features. The test data are not used for these parameter choices. The fixed test split has appeared in earlier project reports, so the refreshed test scores are descriptive rather than a new untouched benchmark.

Validation grids were deliberately small and deterministic:

- Logistic regression: <code>C = [0.03, 0.1, 0.3, 1.0]</code>; selected <code>C = 0.1</code>.
- RBF SVM: <code>C = [0.5, 1, 2, 4]</code>, <code>gamma = [0.0003, 0.001, 0.003]</code>; selected <code>C = 4</code>, <code>gamma = 0.001</code>.
- Random forest: <code>n_estimators = [200, 400]</code>, <code>min_samples_leaf = [2, 4, 8]</code>, <code>max_features = sqrt</code>; selected 400 trees and leaf size 4.
- Ordinal head: L2 strengths <code>[0.001, 0.01, 0.1, 1.0]</code>; selected <code>0.1</code> by validation Macro-F1, with QWK and accuracy tie-breaks.

Reproduce the experiments:

<pre><code>python scripts/tune_comparison_models.py
python scripts/evaluate_ordinal_head.py</code></pre>

They save the selected parameters, validation scores, predictions, and comparison results under reports/.

Measured on the same 531-image APTOS test partition:

| Model approach | Accuracy | Macro-F1 | Quadratic weighted kappa | Referable sensitivity | Referable specificity |
|---|---:|---:|---:|---:|---:|
| EfficientNet-B0 image model | 84.0% | 0.690 | 0.892 | 91.4% | 94.4% |
| Logistic regression on shared image features | 82.7% | 0.668 | 0.891 | 91.9% | 93.8% |
| RBF SVM on shared image features | 84.0% | 0.680 | 0.907 | 93.8% | 93.5% |
| Random forest on shared image features | 84.2% | 0.704 | 0.907 | 92.9% | 93.5% |
| Cumulative ordinal head on shared image features | 82.5% | 0.677 | 0.913 | 92.4% | 93.8% |

The random forest has the highest descriptive test Macro-F1 in this comparison, while the ordinal head has the highest QWK. EfficientNet remains the upload model because it directly classifies images and supports the current Grad-CAM explanation. The ordinal result is a feature-head experiment, not a separately ordinally trained CNN; it was not promoted because its validation Macro-F1 was below the baseline.

## Hyperparameter and imbalance decisions

APTOS is imbalanced: the training split contains 1,258 No DR images and 127 Severe images (about a 9.9:1 ratio). We compared ordinary cross-entropy with inverse-square-root class weighting. At the original learning rate (0.0003), unweighted loss had higher validation Macro-F1 (0.651 vs. 0.642). In the saved lower-learning-rate candidates, inverse-square-root weighting at learning rate 0.00003 reached validation Macro-F1 0.676, compared with 0.658 for the matching unweighted candidate. We selected weighting together with that learning rate based on validation Macro-F1; rare classes receive more contribution to the training loss, but weighting is not guaranteed to improve every grade or metric.

The learning-rate candidates were 0.00001, 0.00003, and 0.0001; weight-decay candidates were 0.00001, 0.0001, and 0.001. Each candidate continued from the same preserved checkpoint for one epoch. The search was stepwise, not a full factorial grid across all settings. Validation Macro-F1 was the main selection measure because it weights all five grades equally; quadratic weighted kappa and accuracy were tie-breakers. The held-out test partition was not used for model selection. See `reports/hyperparameter_search.csv` and `.json` for the tested candidates and scores.

## Live website and charts

The [GitHub Pages website](https://ujwal588.github.io/Diabetic-Retinopathy-Severity-Screening/) now visualizes the five-approach comparison, validation Macro-F1 candidates, training-set class imbalance, per-grade recall, and a reliability diagram for temperature scaling. It also shows bootstrap uncertainty intervals. The page itself is static, but its image-screening panel can call a loopback-only service that runs the trained model on your computer; GitHub Pages never receives the image or runs the model.

The website comparison and calibration chart use saved report files under web/; the Pages workflow syncs them from reports/ during deployment.

## Use the GitHub Pages upload with local inference

The browser page cannot start a program on your computer. Start the small local connector first, and leave its terminal window open while screening:

```powershell
python local_inference.py
```

Then open the live site, choose **Connect local model**, allow loopback access if your browser asks, select a JPEG or PNG image, and choose **Run local screening**. The page shows the predicted grade, five class scores, and the uploaded image beside its Grad-CAM heat map. **Print / save report** opens the browser print dialog; choose **Save as PDF** to keep a report.

The connector binds only to `127.0.0.1` (this computer), checks the uploaded image, and processes it in memory without writing it to disk. It requires the trained checkpoint at `artifacts/checkpoints/best_model.pt`. If the checkpoint is missing, train the model using the command above in the Train section. Use Python 3.10–3.12 and the installed PyTorch/torchvision setup described in Setup.

Chrome and Edge may ask for Loopback network permission because the public HTTPS site is connecting to a local service. The site requests this only after you click **Connect local model**. If access was denied earlier, open the site controls beside the address, set **Loopback network** to **Allow**, reload the page, and connect again. Older browsers without this permission prompt may block the connection; the local Streamlit dashboard remains available with `streamlit run app/app.py`.
## Probability calibration

The project now applies one-parameter temperature scaling to the five image scores. The positive temperature was chosen by minimizing negative log-likelihood on APTOS validation predictions (T = 1.528). On the fixed APTOS test partition, NLL changed from 0.462 to 0.431, multiclass Brier score from 0.235 to 0.228, and 10-bin expected calibration error from 0.051 to 0.023. Accuracy and grade predictions are unchanged because dividing logits by a positive scalar preserves their order.

This calibration is retrospective: the validation partition had already been used for early stopping and training-setting selection. The fixed test partition also appeared in earlier reports. These numbers demonstrate the method and its measured effect in this project; they are not independent calibration evidence or clinical certainty. Reproduce with <code>python scripts/calibrate_scores.py</code>. The report and reliability bins are saved under reports/.

## Current held-out results

The saved APTOS held-out partition has 531 images. Its measured results are:

| Measure | Result | 95% stratified bootstrap interval |
|---|---:|---:|
| Accuracy | 84.0% | 81.2–86.6% |
| Macro-F1 | 69.0% | 63.2–74.6% |
| Quadratic weighted kappa | 0.892 | 0.863–0.918 |
| Referable sensitivity (grades 2–4) | 91.4% | 87.6–94.8% |
| Referable specificity (grades 0–1) | 94.4% | 92.2–96.6% |

The results are from one stratified split of one dataset, and this fixed test partition was reported in prior project iterations. They are not a head-to-head comparison with published systems, do not establish performance on other cameras or populations, and do not indicate clinical reliability. Per-grade metrics and confusion matrix are generated by evaluation. Bootstrap intervals quantify sampling uncertainty for this split only.

## Explanation and limitations

Grad-CAM highlights image regions that influenced the selected output. It is a post-hoc visualization, not a lesion detector or clinical rationale. Output scores use post-hoc temperature scaling fitted on the existing validation partition; that partition had also informed earlier model choices, so the calibration is retrospective. An independent external test is not claimed: the IDRiD official test set was used in earlier project scoring and comparisons. The five-grade model uses inverse-square-root weighted loss to address the training split imbalance, and the referable flag is derived from the predicted grade: grades 2–4 are marked referable, while grades 0–1 are marked non-referable. A real eye concern should be assessed by an eye-care professional regardless of the demo result.

## References

- APTOS 2019 Blindness Detection dataset: [Kaggle competition page](https://www.kaggle.com/competitions/aptos2019-blindness-detection).
- M. Tan and Q. V. Le, “EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks,” *Proc. ICML*, 2019, [arXiv:1905.11946](https://arxiv.org/abs/1905.11946).
- R. R. Selvaraju et al., “Grad-CAM: Visual Explanations from Deep Networks via Gradient-Based Localization,” *Proc. ICCV*, 2017, [arXiv:1610.02391](https://arxiv.org/abs/1610.02391).
- W. Cao, V. Mirjalili, and S. Raschka, “Rank consistent ordinal regression for neural networks with application to age estimation,” *Pattern Recognition Letters*, vol. 140, pp. 325–331, 2020, [arXiv:1901.07884](https://arxiv.org/abs/1901.07884).
- C. Guo, G. Pleiss, Y. Sun, and K. Q. Weinberger, “On Calibration of Modern Neural Networks,” *Proc. ICML*, PMLR, vol. 70, pp. 1321–1330, 2017, [PMLR](https://proceedings.mlr.press/v70/guo17a.html).
