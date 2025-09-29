# Credit Card Fraud Detection — Kaggle `creditcard.csv`

This repository contains a Colab-ready Jupyter notebook for fraud detection on the well-known Kaggle **creditcard.csv** dataset (284,807 transactions, 492 frauds, ~0.17% positives).

##  Features
- **Data handling**: stratified train/test split, no leakage, proper scaling.
- **Models compared**:
  - Logistic Regression (balanced)
  - Random Forest (balanced)
  - XGBoost (`scale_pos_weight`)
  - LightGBM (`scale_pos_weight`, optimized on AUCPR)
- **Metrics**: ROC-AUC, PR-AUC, precision/recall trade-offs, and business-driven threshold tuning.
- **Visualizations**: ROC and PR curves for each model.
- **Artifacts**: metrics summary (`metrics_summary.json`), comparison table (`summary_table.csv`), and saved plots.

##  Results (Test Set)
| Model               | ROC-AUC | PR-AUC |
|----------------------|---------|--------|
| **LightGBM**         | 0.980   | 0.882  |
| **XGBoost**          | 0.975   | 0.884  |
| Random Forest        | 0.956   | 0.864  |
| Logistic Regression  | 0.972   | 0.716  |

##  Usage
1. Open the notebook in Google Colab or Jupyter.
2. Place `creditcard.csv` in `/content/` (Colab) or adjust the path locally.
3. Run all cells sequentially. Outputs (plots, metrics, models) are saved in `/outputs`.

##  Notes
- Accuracy is **not** a good metric here due to extreme class imbalance.
- PR-AUC and threshold tuning are more meaningful for fraud detection tasks.
- The notebook is structured with Markdown sections for readability and reuse in academic or professional projects.

---
