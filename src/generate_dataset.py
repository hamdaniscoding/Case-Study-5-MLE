"""Generate a realistic synthetic hiring dataset for the Bias Audit case study."""

from pathlib import Path
import numpy as np
import pandas as pd


def generate_recruitment_dataset(
    output_path: str | Path = "data/recruitment_data.csv",
    n_samples: int = 1500,
    seed: int = 42,
) -> pd.DataFrame:
    """Create a synthetic recruitment dataset with realistic demographic disparities.

    Columns match the standard recruitment classification schema:
    Age, Gender (0=Female, 1=Male), EducationLevel, ExperienceYears,
    PreviousCompanies, DistanceFromCompany, InterviewScore, SkillScore,
    PersonalityScore, RecruitmentStrategy, HiringDecision.
    """
    rng = np.random.default_rng(seed)

    # Protected attribute: 0 = Female (unprivileged), 1 = Male (privileged)
    gender = rng.binomial(1, 0.55, size=n_samples)

    age = np.clip(rng.normal(33, 7, size=n_samples).round().astype(int), 21, 58)
    education_level = rng.choice([1, 2, 3, 4], size=n_samples, p=[0.20, 0.42, 0.28, 0.10])
    experience_years = np.clip(
        (age - 21) * 0.55 + rng.normal(0, 2.2, size=n_samples),
        0,
        25,
    ).round().astype(int)
    previous_companies = np.clip(rng.poisson(1.8 + 0.08 * experience_years), 1, 8)

    # Proxy feature weakly correlated with gender (e.g., commute / referral network channel)
    distance_from_company = np.clip(
        rng.normal(22 - 4.5 * gender, 10, size=n_samples), 1.0, 50.0
    ).round(2)

    # Merit / evaluation scores (equal true capability distribution across gender)
    skill_score = np.clip(
        rng.normal(62 + 1.1 * experience_years + 2.0 * education_level, 14, size=n_samples),
        10,
        100,
    ).round().astype(int)
    interview_score = np.clip(
        rng.normal(58 + 0.25 * skill_score, 15, size=n_samples),
        10,
        100,
    ).round().astype(int)
    personality_score = np.clip(rng.normal(65, 16, size=n_samples), 15, 100).round().astype(int)

    # Recruitment strategy: 1 = Aggressive/Referral, 2 = Moderate/Portal, 3 = Passive/Agency
    # Privileged group historically over-represented in Strategy 1 (referrals)
    recruitment_strategy = np.where(
        gender == 1,
        rng.choice([1, 2, 3], size=n_samples, p=[0.48, 0.36, 0.16]),
        rng.choice([1, 2, 3], size=n_samples, p=[0.18, 0.48, 0.34]),
    )

    # Latent hiring propensity combining merit + proxy channel bias + historical gender bias
    merit_logit = (
        -7.9
        + 0.048 * skill_score
        + 0.042 * interview_score
        + 0.018 * personality_score
        + 0.08 * experience_years
        + 0.30 * education_level
        - 0.055 * distance_from_company
        + 0.95 * (recruitment_strategy == 1).astype(float)
        - 0.65 * (recruitment_strategy == 3).astype(float)
        + 0.85 * gender
        + rng.normal(0, 0.55, size=n_samples)
    )
    hire_prob = 1.0 / (1.0 + np.exp(-merit_logit))
    hiring_decision = rng.binomial(1, hire_prob)

    df = pd.DataFrame(
        {
            "Age": age,
            "Gender": gender,
            "EducationLevel": education_level,
            "ExperienceYears": experience_years,
            "PreviousCompanies": previous_companies,
            "DistanceFromCompany": distance_from_company,
            "InterviewScore": interview_score,
            "SkillScore": skill_score,
            "PersonalityScore": personality_score,
            "RecruitmentStrategy": recruitment_strategy,
            "HiringDecision": hiring_decision,
        }
    )

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    return df


if __name__ == "__main__":
    dataset = generate_recruitment_dataset()
    print(f"Saved dataset with shape {dataset.shape} to data/recruitment_data.csv")
    print("Hiring rate by Gender (0=Female, 1=Male):")
    print(dataset.groupby("Gender")["HiringDecision"].mean().round(4))
