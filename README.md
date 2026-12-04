# Loan Approval Prediction

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white)](https://jupyter.org/)
[![Scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)

A data analysis project exploring the factors behind loan approval decisions using Python and logistic regression.

## Overview

The project analyzes **4,269 applicant records** to uncover patterns across income, assets, employment, education, dependents, and CIBIL score. It combines exploratory analysis, statistical testing, and a baseline machine-learning model.

**Dataset snapshot**

- 2,656 approved applications
- 1,613 rejected applications
- No missing values
- No duplicate records

## Highlights

- CIBIL score strongly influences approval patterns
- Asset values differ significantly between approved and rejected applicants
- Income is associated with loan amount and asset values
- Dependents, education, and employment show meaningful approval differences
- Baseline model test accuracy: **91.1%**

> This project is for educational analysis and is not intended for real-world lending decisions.

## Tools

`Python` · `Pandas` · `NumPy` · `Scikit-learn` · `SciPy` · `Matplotlib` · `Seaborn` · `Jupyter`

## Run Locally

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Open the notebook:

```powershell
jupyter notebook Script\loan_approval_analysis.ipynb
```

Or run the Python baseline:

```powershell
python Script\loan_approval_analysis.py
```
