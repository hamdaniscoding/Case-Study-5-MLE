"""End-to-end Hiring Algorithm Bias Audit pipeline using IBM AIF360 and SHAP."""

from __future__ import annotations

import warnings
from pathlib import Path

warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap

from aif360.algorithms.postprocessing import EqOddsPostprocessing
from aif360.algorithms.preprocessing import Reweighing
from aif360.datasets import BinaryLabelDataset
from aif360.metrics import ClassificationMetric
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
PRIVILEGED_GROUPS = [{"Gender": 1}]
UNPRIVILEGED_GROUPS = [{"Gender": 0}]


def load_and_clean_data(csv_path: str | Path) -> pd.DataFrame:
    """Load hiring CSV and normalize binary Gender and HiringDecision labels."""
    df = pd.read_csv(csv_path)
    data = df.copy()
    data.columns = data.columns.str.strip()
    data = data.drop_duplicates()

    required = ["Gender", "HiringDecision"]
    missing = [col for col in required if col not in data.columns]
    if missing:
        raise ValueError(f"Required columns missing: {missing}")

    if not pd.api.types.is_numeric_dtype(data["HiringDecision"]):
        target_map = {
            "1": 1, "yes": 1, "hired": 1, "selected": 1, "true": 1,
            "0": 0, "no": 0, "not hired": 0, "rejected": 0, "false": 0,
        }
        data["HiringDecision"] = (
            data["HiringDecision"].astype(str).str.strip().str.lower().map(target_map)
        )

    if not pd.api.types.is_numeric_dtype(data["Gender"]):
        gender_map = {"male": 1, "m": 1, "man": 1, "female": 0, "f": 0, "woman": 0}
        data["Gender"] = data["Gender"].astype(str).str.strip().str.lower().map(gender_map)

    data = data.dropna(subset=["Gender", "HiringDecision"]).copy()

    for col in required:
        unique_vals = sorted(pd.Series(data[col].unique()).tolist())
        if len(unique_vals) != 2:
            raise ValueError(f"{col} must have exactly two categories; found {unique_vals}")
        if set(unique_vals) != {0, 1}:
            data[col] = data[col].map({unique_vals[0]: 0, unique_vals[1]: 1})

    data["Gender"] = data["Gender"].astype(int)
    data["HiringDecision"] = data["HiringDecision"].astype(int)
    return data


def make_aif_dataset(
    X_processed: pd.DataFrame, labels: pd.Series, gender_values: pd.Series
) -> BinaryLabelDataset:
    """Convert processed features, labels, and Gender into an AIF360 BinaryLabelDataset."""
    frame = X_processed.reset_index(drop=True).copy()
    frame["Gender"] = np.asarray(gender_values).astype(int)
    frame["HiringDecision"] = np.asarray(labels).astype(int)
    return BinaryLabelDataset(
        df=frame,
        label_names=["HiringDecision"],
        protected_attribute_names=["Gender"],
        favorable_label=1,
        unfavorable_label=0,
    )


def make_prediction_dataset(
    model: LogisticRegression, X_processed: pd.DataFrame, template_dataset: BinaryLabelDataset
) -> BinaryLabelDataset:
    """Attach classifier predictions and probabilities to an AIF360 dataset copy."""
    predicted = template_dataset.copy(deepcopy=True)
    predicted.labels = model.predict(X_processed).reshape(-1, 1)
    predicted.scores = model.predict_proba(X_processed)[:, 1].reshape(-1, 1)
    return predicted


def calculate_fairness(
    true_dataset: BinaryLabelDataset,
    predicted_dataset: BinaryLabelDataset,
    model_name: str,
) -> tuple[ClassificationMetric, dict]:
    """Compute accuracy, Demographic Parity, and Equalized Odds metrics."""
    metric = ClassificationMetric(
        true_dataset,
        predicted_dataset,
        unprivileged_groups=UNPRIVILEGED_GROUPS,
        privileged_groups=PRIVILEGED_GROUPS,
    )
    accuracy = accuracy_score(true_dataset.labels.ravel(), predicted_dataset.labels.ravel())
    result = {
        "Model": model_name,
        "Accuracy": float(accuracy),
        "Demographic Parity Difference": float(metric.statistical_parity_difference()),
        "Demographic Parity Ratio": float(metric.disparate_impact()),
        "TPR Difference": float(metric.true_positive_rate_difference()),
        "FPR Difference": float(metric.false_positive_rate_difference()),
        "Average Odds Difference": float(metric.average_odds_difference()),
    }
    return metric, result


def prepare_splits(data: pd.DataFrame) -> dict:
    """Create stratified train/val/test splits and fit preprocessing pipeline."""
    X = data.drop(columns=["HiringDecision", "Gender"]).dropna(axis=1, how="all")
    y = data["HiringDecision"]
    gender = data["Gender"]

    X_train, X_temp, y_train, y_temp, g_train, g_temp = train_test_split(
        X, y, gender, test_size=0.30, random_state=RANDOM_STATE, stratify=y
    )
    X_val, X_test, y_val, y_test, g_val, g_test = train_test_split(
        X_temp, y_temp, g_temp, test_size=0.50, random_state=RANDOM_STATE, stratify=y_temp
    )

    numeric_cols = X_train.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = [c for c in X_train.columns if c not in numeric_cols]

    transformers = []
    if numeric_cols:
        transformers.append(
            (
                "numeric",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                numeric_cols,
            )
        )
    if categorical_cols:
        transformers.append(
            (
                "categorical",
                Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("onehot", OneHotEncoder(handle_unknown="ignore"))]),
                categorical_cols,
            )
        )

    preprocessor = ColumnTransformer(transformers=transformers)
    X_train_arr = preprocessor.fit_transform(X_train)
    X_val_arr = preprocessor.transform(X_val)
    X_test_arr = preprocessor.transform(X_test)
    feature_names = [name.split("__", 1)[-1] for name in preprocessor.get_feature_names_out()]

    return {
        "X_train_raw": X_train,
        "X_test_raw": X_test,
        "X_train": pd.DataFrame(X_train_arr, columns=feature_names, index=X_train.index),
        "X_val": pd.DataFrame(X_val_arr, columns=feature_names, index=X_val.index),
        "X_test": pd.DataFrame(X_test_arr, columns=feature_names, index=X_test.index),
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "g_train": g_train,
        "g_val": g_val,
        "g_test": g_test,
        "feature_names": feature_names,
    }


def save_eda_plots(data: pd.DataFrame, output_dir: Path) -> None:
    """Save gender & hiring distribution and observed hiring rate plots."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    sns.countplot(data=data, x="Gender", ax=axes[0], palette="Set2")
    axes[0].set_title("Gender Distribution (0=Female, 1=Male)")
    axes[0].set_xlabel("Gender")

    sns.countplot(data=data, x="HiringDecision", ax=axes[1], palette="Set1")
    axes[1].set_title("Hiring Decision Distribution")
    axes[1].set_xlabel("0 = Not Hired, 1 = Hired")

    hiring_rates = data.groupby("Gender")["HiringDecision"].mean()
    hiring_rates.plot(kind="bar", ax=axes[2], color=["#e07a5f", "#3d405b"])
    axes[2].set_title("Observed Hiring Rate by Gender")
    axes[2].set_ylabel("Proportion Hired")
    axes[2].set_xlabel("Gender (0=Female, 1=Male)")
    axes[2].set_xticklabels(["Female (0)", "Male (1)"], rotation=0)

    plt.tight_layout()
    plt.savefig(output_dir / "eda_hiring_rates.png", dpi=150)
    plt.close(fig)


def save_comparison_plots(comparison: pd.DataFrame, output_dir: Path) -> None:
    """Save fairness disparity and accuracy comparison bar charts."""
    fig, ax = plt.subplots(figsize=(10, 5))
    comparison[["Demographic Parity Difference", "TPR Difference", "FPR Difference"]].abs().plot(
        kind="bar", ax=ax
    )
    ax.set_title("Fairness Comparison: Absolute Group Differences (Closer to 0 is Fairer)")
    ax.set_ylabel("Absolute Difference")
    ax.set_xticklabels(comparison.index, rotation=15, ha="right")
    plt.tight_layout()
    plt.savefig(output_dir / "fairness_comparison.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    comparison["Accuracy"].plot(kind="bar", ax=ax, color=["#457b9d", "#2a9d8f", "#264653"])
    ax.set_title("Model Accuracy Comparison")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.0)
    ax.set_xticklabels(comparison.index, rotation=15, ha="right")
    plt.tight_layout()
    plt.savefig(output_dir / "accuracy_comparison.png", dpi=150)
    plt.close(fig)


def generate_shap_explanations(
    model: LogisticRegression,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    output_dir: Path,
) -> list[dict]:
    """Compute SHAP values, save global & local plots, and return stakeholder summaries."""
    background = X_train.sample(n=min(100, len(X_train)), random_state=RANDOM_STATE)
    explain_data = X_test.iloc[: min(150, len(X_test))]

    explainer = shap.Explainer(model, background)
    shap_values = explainer(explain_data)

    plt.figure(figsize=(9, 5))
    shap.plots.bar(shap_values, show=False)
    plt.tight_layout()
    plt.savefig(output_dir / "shap_bar.png", dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(9, 5))
    shap.plots.beeswarm(shap_values, show=False)
    plt.tight_layout()
    plt.savefig(output_dir / "shap_beeswarm.png", dpi=150, bbox_inches="tight")
    plt.close()

    preds = model.predict(explain_data)
    probs = model.predict_proba(explain_data)[:, 1]

    # Pick one hired candidate and one rejected candidate for stakeholder review
    hired_idx = int(np.where(preds == 1)[0][0]) if np.any(preds == 1) else 0
    rejected_idx = int(np.where(preds == 0)[0][0]) if np.any(preds == 0) else min(1, len(explain_data) - 1)

    summaries = []
    for label, pos in [("hired_candidate", hired_idx), ("rejected_candidate", rejected_idx)]:
        plt.figure(figsize=(9, 5))
        shap.plots.waterfall(shap_values[pos], show=False)
        plt.tight_layout()
        plt.savefig(output_dir / f"shap_waterfall_{label}.png", dpi=150, bbox_inches="tight")
        plt.close()

        sv = shap_values[pos].values
        order = np.argsort(np.abs(sv))[::-1][:4]
        top_factors = [
            {"feature": explain_data.columns[i], "shap_impact": float(sv[i])}
            for i in order
        ]
        summaries.append(
            {
                "case": label,
                "test_row_index": int(explain_data.index[pos]),
                "actual": int(y_test.loc[explain_data.index[pos]]),
                "predicted": int(preds[pos]),
                "hire_probability": float(probs[pos]),
                "top_factors": top_factors,
            }
        )

    return summaries


def run_audit(
    csv_path: str | Path = "data/recruitment_data.csv",
    output_dir: str | Path = "outputs",
) -> dict:
    """Execute the full bias audit pipeline and persist metrics, plots, and reports."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    data = load_and_clean_data(csv_path)
    save_eda_plots(data, out_dir)

    splits = prepare_splits(data)
    train_aif = make_aif_dataset(splits["X_train"], splits["y_train"], splits["g_train"])
    val_aif = make_aif_dataset(splits["X_val"], splits["y_val"], splits["g_val"])
    test_aif = make_aif_dataset(splits["X_test"], splits["y_test"], splits["g_test"])

    # 1. Baseline Logistic Regression
    original_model = LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)
    original_model.fit(splits["X_train"], splits["y_train"])
    orig_test_aif = make_prediction_dataset(original_model, splits["X_test"], test_aif)
    _, orig_result = calculate_fairness(test_aif, orig_test_aif, "Original Model")

    # 2. Pre-processing mitigation: Reweighing
    reweigher = Reweighing(
        unprivileged_groups=UNPRIVILEGED_GROUPS,
        privileged_groups=PRIVILEGED_GROUPS,
    )
    reweigher.fit(train_aif)
    train_aif_rw = reweigher.transform(train_aif)
    X_train_rw = pd.DataFrame(train_aif_rw.features, columns=train_aif_rw.feature_names).drop(
        columns=["Gender"]
    )
    reweighed_model = LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)
    reweighed_model.fit(
        X_train_rw,
        train_aif_rw.labels.ravel(),
        sample_weight=train_aif_rw.instance_weights,
    )
    rw_test_aif = make_prediction_dataset(reweighed_model, splits["X_test"], test_aif)
    _, rw_result = calculate_fairness(test_aif, rw_test_aif, "After Reweighing")

    # 3. Post-processing mitigation: Equalized Odds Post-processing
    rw_val_aif = make_prediction_dataset(reweighed_model, splits["X_val"], val_aif)
    eq_odds = EqOddsPostprocessing(
        unprivileged_groups=UNPRIVILEGED_GROUPS,
        privileged_groups=PRIVILEGED_GROUPS,
        seed=RANDOM_STATE,
    )
    eq_odds.fit(dataset_true=val_aif, dataset_pred=rw_val_aif)
    final_test_aif = eq_odds.predict(rw_test_aif)
    _, post_result = calculate_fairness(
        test_aif, final_test_aif, "After Equalized Odds Post-processing"
    )

    comparison = pd.DataFrame([orig_result, rw_result, post_result]).set_index("Model")
    comparison.to_csv(out_dir / "fairness_comparison.csv")
    save_comparison_plots(comparison, out_dir)

    # Confusion matrix for final model
    final_labels = final_test_aif.labels.ravel()
    cm = confusion_matrix(splits["y_test"], final_labels)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Not Hired", "Hired"],
        yticklabels=["Not Hired", "Hired"],
        ax=ax,
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix - Post-processed Predictions")
    plt.tight_layout()
    plt.savefig(out_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # 4. SHAP Explainability
    shap_summaries = generate_shap_explanations(
        reweighed_model, splits["X_train"], splits["X_test"], splits["y_test"], out_dir
    )

    # Write concise stakeholder report
    cols = ["Model"] + list(comparison.columns)
    header = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join(["---"] * len(cols)) + " |"
    rows = []
    for idx, row in comparison.round(4).iterrows():
        vals = [str(idx)] + [f"{v:.4f}" for v in row.values]
        rows.append("| " + " | ".join(vals) + " |")
    comparison_md = "\n".join([header, sep, *rows])

    report_lines = [
        "# Hiring Algorithm Bias Audit — Stakeholder Report\n",
        f"- Dataset size: **{len(data)}** candidates "
        f"(Female=0: {(data['Gender'] == 0).sum()}, Male=1: {(data['Gender'] == 1).sum()})",
        f"- Observed historical hiring rates: Female={data.loc[data['Gender']==0, 'HiringDecision'].mean():.2%}, "
        f"Male={data.loc[data['Gender']==1, 'HiringDecision'].mean():.2%}\n",
        "## Fairness & Accuracy Comparison (Test Set)\n",
        comparison_md,
        "\n## Individual Decision Explanations (SHAP)\n",
    ]
    for item in shap_summaries:
        decision_str = "Hired" if item["predicted"] == 1 else "Not Hired"
        report_lines.append(
            f"### {item['case'].replace('_', ' ').title()} (Row #{item['test_row_index']})\n"
            f"- Predicted Decision: **{decision_str}** (Hire probability: {item['hire_probability']:.2%}, Actual: {item['actual']})\n"
            "- Top contributing features:"
        )
        for f in item["top_factors"]:
            direction = "increased" if f["shap_impact"] > 0 else "decreased"
            report_lines.append(
                f"  - `{f['feature']}` {direction} hiring log-odds by `{f['shap_impact']:+.4f}`"
            )
        report_lines.append("")

    report_lines.append("## Final Post-processed Classification Report\n")
    report_lines.append("```text\n" + classification_report(splits["y_test"], final_labels) + "```")

    (out_dir / "stakeholder_report.md").write_text("\n".join(report_lines), encoding="utf-8")

    return {
        "comparison": comparison,
        "shap_summaries": shap_summaries,
        "classification_report": classification_report(splits["y_test"], final_labels),
    }


if __name__ == "__main__":
    results = run_audit()
    print("\n=== Fairness & Accuracy Comparison ===")
    print(results["comparison"].round(4).to_string())
    print("\n=== Final Classification Report ===")
    print(results["classification_report"])
