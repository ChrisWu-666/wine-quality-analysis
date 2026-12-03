# Red Wine Quality Analysis & Prediction

An end-to-end data analysis and machine learning project exploring how physicochemical measurements relate to red wine quality. Includes an interactive Streamlit dashboard.

## Project overview

- Data quality: 1,599 original observations, 11 input features, zero missing values and 240 exact duplicate rows (1,359 unique rows).
- Exploratory analysis: distributions, outliers, correlations and feature relationships.
- Classification: Logistic Regression, Decision Tree and Random Forest.
- Interactive prediction: enter chemical measurements and explore estimated class probabilities.

## Evaluation

The portfolio version removes exact duplicates before a stratified 80/20 split (seed 42). Low = quality <= 4, Medium = 5–6, High = >= 7. Scaling is applied only to logistic regression. The following results were obtained by running the revised training script:

| Model | Accuracy | Macro F1 | Balanced accuracy |
|---|---:|---:|---:|
| Logistic Regression | 80.51% | 45.74% | 43.56% |
| Decision Tree | 79.04% | 49.22% | 47.62% |
| Random Forest | 81.99% | 50.65% | 47.32% |

The original coursework reported 86.88% Random Forest accuracy on a different, non-deduplicated split. The results are not directly comparable. Minority-class recall remains limited (Random Forest: Low 15%, High 32%); accuracy alone is misleading. Feature associations do not establish causality. No external validation or probability calibration has been performed.

## Run locally

Python 3.11 recommended.

```bash
pip install -r requirements.txt
python -m src.model
streamlit run app.py
```

Open `notebooks/wine_quality_analysis.ipynb` in Jupyter for the analysis walkthrough (install Jupyter separately if needed). For Streamlit Community Cloud, connect the GitHub repository and select `app.py` as the entry point.

## Repository structure

- `data/`: red wine dataset
- `notebooks/`: revised analysis notebook
- `src/model.py`: reusable training and evaluation
- `reports/model_metrics.csv`: revised holdout metrics
- `app.py`: interactive dashboard

## Dataset and attribution

Wine Quality, Cortez et al. (2009), UCI Machine Learning Repository, https://doi.org/10.24432/C56S3T. The supplied CSV is the red wine subset. Dataset license: CC BY 4.0 (see UCI dataset page). Original coursework used the Kaggle mirror: https://www.kaggle.com/datasets/uciml/red-wine-quality-cortez-et-al-2009.

This repository is a revised portfolio adaptation of a COMP5712M Programming for Data Science group coursework project at the University of Leeds. Original group contributions are acknowledged; this adaptation does not claim sole authorship of the original coursework. Confirm permission to publish group work and compliance with university coursework policies before making the repository public.
