# Red Wine Quality Analysis & Prediction

An end-to-end data analysis and machine learning project exploring how physicochemical measurements relate to red wine quality. Includes an interactive Streamlit dashboard.

## Project overview

- Data quality: 1,599 original observations, 11 input features, zero missing values and 240 exact duplicate rows (1,359 unique rows).
- Exploratory analysis: distributions, outliers, correlations and feature relationships.
- Classification: Logistic Regression, Decision Tree and Random Forest.
- Interactive prediction: enter chemical measurements and explore estimated class probabilities.
- **Data audit**: duplicate counts, missing-value checks, target balance and downloadable clean data.
- **EDA studio**: flexible histograms, feature scatterplots, Pearson correlation heatmap and raw-score breakdown.
- **Model comparison**: class-level precision/recall/F1, confusion matrices, one-vs-rest ROC and precision–recall curves.
- **Explainability**: holdout permutation importance scored with Macro F1 and Random Forest impurity importance.
- **Error explorer**: inspect high-confidence mistakes, filter by actual class and export misclassified records.
- **Prediction sandbox**: adjust all 11 variables, choose a classifier, inspect class-score estimates and export inputs.
- **Case-study report**: reproducible protocol, CSV exports, limitations and a hiring-manager-friendly walkthrough.

## Evaluation

The portfolio version removes exact duplicates before a stratified 80/20 split (seed 42). Low = quality <= 4, Medium = 5–6, High = >= 7. Scaling is applied only to logistic regression. The following results were obtained by running the revised training script:

| Model | Accuracy | Macro F1 | Balanced accuracy |
|---|---:|---:|---:|
| Logistic Regression | 80.51% | 45.74% | 43.56% |
| Decision Tree | 79.04% | 49.22% | 47.62% |
| Random Forest | 81.99% | 50.65% | 47.32% |

The original coursework reported 86.88% Random Forest accuracy on a different, non-deduplicated split. The results are not directly comparable. Minority-class recall remains limited (Random Forest: Low 15%, High 32%); accuracy alone is misleading. Feature associations do not establish causality. No external validation or probability calibration has been performed. Permutation importance quantifies model reliance on features, not causal influence; SHAP is not implemented in the new dashboard and should not be claimed as an implemented feature.

## Run locally

Python 3.11 recommended.

```bash
pip install -r requirements.txt
python -m src.model
streamlit run app.py
```

Open `notebooks/wine_quality_analysis.ipynb` in Jupyter for the analysis walkthrough (install Jupyter separately if needed). For Streamlit Community Cloud, connect the GitHub repository and select `app.py` as the entry point. The interactive dashboard includes six tabs; no API key is required.

## Repository structure

- `data/`: red wine dataset
- `notebooks/`: revised analysis notebook
- `src/model.py`: reusable training and evaluation
- `reports/model_metrics.csv`: revised holdout metrics
- `app.py`: interactive dashboard

## Dataset and attribution

Wine Quality, Cortez et al. (2009), UCI Machine Learning Repository, https://doi.org/10.24432/C56S3T. The supplied CSV is the red wine subset. Dataset license: CC BY 4.0 (see UCI dataset page). Original coursework used the Kaggle mirror: https://www.kaggle.com/datasets/uciml/red-wine-quality-cortez-et-al-2009.

This repository is a revised portfolio adaptation of a COMP5712M Programming for Data Science group coursework project at the University of Leeds. Original group contributions are acknowledged; this adaptation does not claim sole authorship of the original coursework. Confirm permission to publish group work and compliance with university coursework policies before making the repository public.

## Recruiter walkthrough

1. **Data audit** — verify 1,599 source rows and 240 duplicate rows; explain class imbalance.
2. **Explore relationships** — compare alcohol and volatile acidity, then discuss correlation versus causation.
3. **Model comparison** — inspect Macro F1 alongside accuracy and identify minority-class weaknesses with precision–recall plots.
4. **Explain & diagnose** — inspect permutation importance and a sample of incorrectly classified records.
5. **Prediction sandbox** — enter measurements, compare model class-score estimates, and discuss calibration limitations.

These additions extend the original portfolio implementation; original coursework results remain distinguishable from revised test metrics.

## Publish the Streamlit site on Render

This repository includes a `Dockerfile`, `render.yaml` and `.dockerignore`.
After connecting GitHub to a Render account:

1. Open the [Render Dashboard](https://dashboard.render.com/) and choose **New → Blueprint**.
2. Select the GitHub repository `ChrisWu-666/wine-quality-analysis`.
3. Confirm the Blueprint file is `render.yaml` and review the free-plan service.
4. Approve deployment, then open the assigned `*.onrender.com` URL and confirm all six tabs.
5. Check the **Events** and **Logs** pages if the build or health check fails.

The application is a Streamlit service on `0.0.0.0` and Render's `PORT` variable, and the health check is `/_stcore/health`. The first request on a sleeping free service can take longer than subsequent requests. Do not claim deployment until the public URL is reachable.
