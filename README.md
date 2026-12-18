# PulseCare Lesson 8 Assignment

This project trains a logistic regression classifier to predict abnormal heart-rate alerts and a linear regression model to predict systolic blood pressure. It also includes a visual report script that saves three charts under `figures/`.

The included patient monitoring CSV is labeled synthetic.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run the models

```bash
python pulsecare_lesson8_models.py
```

The notebook can be opened in Jupyter and run from this folder. Both model files use `Synthetic_patient-HealthCare-Monitoring_dataset.csv` by default.

## Generate the charts

```bash
python pulsecare_visual_report.py
```
