# Case Study 5: Bias Audit of a Hiring Algorithm

## Project Overview
This project performs an end-to-end algorithmic fairness audit on a hiring classification system using **IBM AI Fairness 360 (AIF360)** and **SHAP (SHapley Additive exPlanations)**. It measures baseline demographic disparities across gender (`Female = 0`, `Male = 1`), applies both pre-processing (**Reweighing**) and post-processing (**Equalized Odds**) bias mitigation techniques, and generates stakeholder-friendly global and local explanations for individual hiring decisions.

## Objectives
- Detect demographic disparities in historical hiring data and model predictions.
- Measure **Demographic Parity** (Statistical Parity Difference & Disparate Impact Ratio) and **Equalized Odds** (TPR Difference, FPR Difference, Average Odds Difference).
- Apply **Reweighing** (pre-processing) to reduce training bias.
- Apply **Equalized Odds Post-processing** (fit on validation split, evaluated on held-out test split).
- Explain global feature importance and individual candidate decisions to stakeholders using **SHAP**.

## Technologies Used
- Python 3.12
- Pandas & NumPy
- Scikit-learn (`LogisticRegression`, `ColumnTransformer`, `StandardScaler`)
- IBM AI Fairness 360 (`BinaryLabelDataset`, `Reweighing`, `EqOddsPostprocessing`, `ClassificationMetric`)
- SHAP (`Explainer`, bar, beeswarm, and waterfall plots)
- Matplotlib & Seaborn
- Jupyter Notebook

## Methodology
1. **Dataset Loading & Cleaning**: Load `data/recruitment_data.csv` (1,500 candidate records; 677 Female, 823 Male) and standardize binary labels (`Gender` and `HiringDecision`).
2. **Exploratory Data Analysis**: Inspect class balance and observed hiring rates by gender (Female: 45.79%, Male: 74.97%).
3. **Baseline Classifier**: Train a `LogisticRegression` classifier excluding the protected `Gender` attribute and audit its test-set fairness.
4. **Reweighing (Pre-processing)**: Compute AIF360 instance weights per `(Gender, HiringDecision)` subgroup and retrain the weighted classifier.
5. **Equalized Odds Post-processing**: Fit AIF360 `EqOddsPostprocessing` on the validation set and evaluate on the untouched test set.
6. **SHAP Explainability**: Generate global bar/beeswarm summaries and individual candidate waterfall explanations for hired and rejected decisions.

## Audit Results (Test Set, n = 225)

| Model | Accuracy | Demographic Parity Diff | Disparate Impact Ratio | TPR Diff | FPR Diff | Average Odds Diff |
| --- | --- | --- | --- | --- | --- | --- |
| Original Model | 0.7556 | -0.1727 | 0.7698 | -0.1381 | 0.0701 | -0.0340 |
| After Reweighing | 0.7600 | -0.1492 | 0.7946 | -0.0946 | 0.0803 | -0.0071 |
| After Equalized Odds Post-processing | 0.7067 | -0.0711 | 0.8903 | 0.0225 | 0.0509 | 0.0367 |

Key takeaways:
- The baseline classifier violated the 80% disparate impact threshold (`0.7698 < 0.80`) despite excluding `Gender` from input features, due to proxy feature correlations (`RecruitmentStrategy`, `DistanceFromCompany`).
- **Reweighing** improved Demographic Parity Ratio to `0.7946` and cut TPR disparity from `-0.1381` to `-0.0946` while slightly increasing accuracy (`0.7600`).
- **Equalized Odds Post-processing** brought Disparate Impact Ratio to `0.8903` (passing the 80% rule) and reduced TPR Difference to `0.0225` and FPR Difference to `0.0509`, with an expected fairness-accuracy trade-off (`0.7067` accuracy).

## Repository Structure
```text
├── bias_audit.ipynb              # Executed Jupyter notebook with inline charts & outputs
├── data/
│   └── recruitment_data.csv      # 1,500-row hiring dataset
├── outputs/
│   ├── accuracy_comparison.png
│   ├── confusion_matrix.png
│   ├── eda_hiring_rates.png
│   ├── fairness_comparison.csv
│   ├── fairness_comparison.png
│   ├── shap_bar.png
│   ├── shap_beeswarm.png
│   ├── shap_waterfall_hired_candidate.png
│   ├── shap_waterfall_rejected_candidate.png
│   └── stakeholder_report.md
├── src/
│   ├── audit_pipeline.py         # End-to-end reproducible CLI pipeline
│   └── generate_dataset.py       # Synthetic hiring dataset generator
├── requirements.txt
└── README.md
```

## How to Run
1. Clone this repository:
   ```bash
   git clone https://github.com/hamdaniscoding/Case-Study-5-MLE.git
   cd Case-Study-5-MLE
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the automated audit pipeline:
   ```bash
   python src/audit_pipeline.py
   ```
4. Or open and run `bias_audit.ipynb` in Jupyter / VS Code.
   *(If you want to use the Kaggle `recruitment_data.csv` dataset instead, place it in the project root; the notebook automatically prefers `./recruitment_data.csv` when present.)*

## Note
This case study uses a synthetic recruitment dataset for educational and fairness-auditing demonstration purposes and should not be used for real-world employment decisions.
