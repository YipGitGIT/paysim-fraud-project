# PaySim Fraud Detection Project

This project analyzes the Kaggle PaySim1 synthetic mobile-money transaction dataset and builds a reproducible fraud detection workflow.

## Deliverables

- `outputs/final_report.md` - Chinese project report with EDA, model results, and recommendations
- `outputs/PaySim_Fraud_Project_Summary.xlsx` - Excel summary dashboard
- `outputs/run_paysim_project.py` - reproducible analysis and modeling script
- `outputs/model_metrics.csv` - holdout model evaluation metrics
- `outputs/type_summary.csv` - fraud summary by transaction type
- `outputs/daily_fraud_summary.csv` - daily fraud trend summary
- `outputs/paysim_fraud_project_package.zip` - packaged submission files

## Dataset

Source: <https://www.kaggle.com/datasets/ealaxi/paysim1>

The raw PaySim CSV is not committed because it is large. Download the dataset from Kaggle and place:

```text
work/paysim1/PS_20174392719_1491204439457_log.csv
```

Then rerun:

```bash
python outputs/run_paysim_project.py
```

## Key Result

PaySim has 6,362,620 transactions and 8,213 fraud cases, with a fraud rate of about 0.129%. A weighted logistic regression model was evaluated with a temporal holdout split and substantially outperformed the dataset's built-in `isFlaggedFraud` flag.

Important caveat: the model uses post-transaction balance fields, so it is best interpreted as a post-transaction monitoring or case-triage demo. A real-time authorization model should be retrained using only pre-approval fields.
