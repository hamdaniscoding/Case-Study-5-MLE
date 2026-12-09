# Hiring Algorithm Bias Audit — Stakeholder Report

- Dataset size: **1500** candidates (Female=0: 677, Male=1: 823)
- Observed historical hiring rates: Female=45.79%, Male=74.97%

## Fairness & Accuracy Comparison (Test Set)

| Model | Accuracy | Demographic Parity Difference | Demographic Parity Ratio | TPR Difference | FPR Difference | Average Odds Difference |
| --- | --- | --- | --- | --- | --- | --- |
| Original Model | 0.7556 | -0.1727 | 0.7698 | -0.1381 | 0.0701 | -0.0340 |
| After Reweighing | 0.7600 | -0.1492 | 0.7946 | -0.0946 | 0.0803 | -0.0071 |
| After Equalized Odds Post-processing | 0.7067 | -0.0711 | 0.8903 | 0.0225 | 0.0509 | 0.0367 |

## Individual Decision Explanations (SHAP)

### Hired Candidate (Row #309)
- Predicted Decision: **Hired** (Hire probability: 96.60%, Actual: 1)
- Top contributing features:
  - `DistanceFromCompany` increased hiring log-odds by `+1.0323`
  - `SkillScore` increased hiring log-odds by `+0.6993`
  - `ExperienceYears` increased hiring log-odds by `+0.5956`
  - `InterviewScore` increased hiring log-odds by `+0.3581`

### Rejected Candidate (Row #465)
- Predicted Decision: **Not Hired** (Hire probability: 27.66%, Actual: 0)
- Top contributing features:
  - `RecruitmentStrategy` decreased hiring log-odds by `-0.7686`
  - `SkillScore` decreased hiring log-odds by `-0.5310`
  - `InterviewScore` increased hiring log-odds by `+0.4818`
  - `DistanceFromCompany` decreased hiring log-odds by `-0.4481`

## Final Post-processed Classification Report

```text
              precision    recall  f1-score   support

           0       0.62      0.62      0.62        86
           1       0.76      0.76      0.76       139

    accuracy                           0.71       225
   macro avg       0.69      0.69      0.69       225
weighted avg       0.71      0.71      0.71       225
```