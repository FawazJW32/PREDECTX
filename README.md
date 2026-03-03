# 📘 Data Preparation – AI4I 2020 Predictive Maintenance

## Overview
This project focuses on the **data preparation phase** for the **AI4I 2020 Predictive Maintenance** dataset.  
**Goal:** Predict machine failures using the provided dataset.

- **Dataset:** 10,000 rows × 14 columns  
- **Target:** Machine failure prediction  

**Files:**

| File | Description |
|------|------------|
| `DataPreparation.ipynb` | Full data preparation notebook |
| `Maintenance_dataset.csv` | Raw dataset |

---

## 🛠 Libraries Used

<p align="left">
  <img src="https://img.shields.io/badge/Pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="Pandas"/>
  <img src="https://img.shields.io/badge/Numpy-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy"/>
  <img src="https://img.shields.io/badge/Matplotlib-ffffff?style=for-the-badge&logo=matplotlib&logoColor=black" alt="Matplotlib"/>
  <img src="https://img.shields.io/badge/Seaborn-4C72B0?style=for-the-badge&logo=seaborn&logoColor=white" alt="Seaborn"/>
  <img src="https://img.shields.io/badge/Scikit--Learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white" alt="Scikit-learn"/>
  <img src="https://img.shields.io/badge/Plotly-3F4F75?style=for-the-badge&logo=plotly&logoColor=white" alt="Plotly"/>
</p>

---

## 🔍 Section 1 – Data Exploration
- Loaded the dataset and checked **shape, data types, and descriptive statistics**  
- No missing values or duplicate rows  
- **Target column (Machine failure)** is imbalanced:  
  - No failure: 96.6%  
  - Failure: 3.4%  
- Detected **outliers** using the IQR method:  
  - Rotational speed: 418  
  - Torque: 69  
- Visualized the data:  


---

##  Section 2 – Data Cleaning
- Dropped non-predictive identifier columns:  
  - `UDI`, `Product ID`  
- Dropped columns causing **data leakage**:  
  - `TWF`, `HDF`, `PWF`, `OSF`, `RNF`  
- Handled outliers using **Winsorization (1st–99th percentile)** without removing rows  


---

## ⚙️ Section 3 – Feature Preparation
### Encoding
- **Ordinal encoding** for `Type` column:  
  - L → 0  
  - M → 1  
  - H → 2  

### Feature Engineering
Created 3 new features:  
1. **Power [W]** = Torque × Angular velocity  
2. **Temp_diff [K]** = Process temperature − Air temperature  
3. **Torque_speed_ratio** = Torque / Rotational speed  


### Split
- **80% Train / 20% Test**  
- Used `stratify=y` to maintain class balance  

### Scaling
- Applied **StandardScaler** — fitted only on training set  

### Feature Selection
- Used **ANOVA F-test**  
- All 9 features passed (p-value < 0.05)  


---

## 📊 Final Output

| Dataset | Shape | Selected Features |
|---------|-------|-----------------|
| X_train | (8000, 9) | Torque_speed_ratio, Torque [Nm], Power [W], Temp_diff [K], Tool wear [min], Air temperature [K], Rotational speed [rpm], Type, Process temperature [K] |
| X_test  | (2000, 9) | Same as X_train |

---

##  Summary
- Data is ready for machine learning after cleaning and preparation  
- Engineered features enhance **predictive value**  
- All outliers have been handled without losing rows  

---

---

# Model Development – AI4I 2020 Predictive Maintenance

## Overview
This section focuses on the machine learning phase of the project.

**Goal**: Build a robust model capable of accurately predicting machine failures while handling severe class imbalance.

- Training Data: 8,000 rows × 9 features
- Test Data: 2,000 rows × 9 features
- Target: Machine failure prediction

**Files**:

| File | Description |
|------|------------|
| Model_Development.ipynb | Full model training and evaluation notebook |
| model_bundle.pkl | Deployment-ready trained model |
| prepared_data.pkl | Cleaned and processed dataset |

---

## Section 1 – Baseline Model

- Trained Logistic Regression as a performance benchmark
- Used class_weight="balanced" to handle imbalance
- Evaluated using ROC-AUC and F1-score

The baseline model struggled with minority class detection, which motivated the use of ensemble learning.

---

## Section 2 – Ensemble Model (XGBoost)

- Implemented XGBoost Classifier
- Suitable for nonlinear relationships and imbalanced datasets
- Strong performance on structured/tabular data

---

## Section 3 – Hyperparameter Tuning

- Applied RandomizedSearchCV
- Used 5-fold Stratified Cross-Validation
- Optimized using ROC-AUC score

Tuned Parameters:
- n_estimators
- max_depth
- learning_rate
- subsample
- colsample_bytree
- min_child_weight
- gamma
- reg_lambda

This improved generalization and reduced overfitting.

---

## Section 4 – Threshold Optimization

Because the dataset is highly imbalanced (3.4% failures), the default probability threshold (0.5) was not optimal.

- Evaluated multiple thresholds on validation set
- Selected threshold that maximized F1-score
```text
Final Threshold Used:
0.64
```
---

## Final Model Performance (Test Set)

**Confusion Matrix**:
```text
[[1886   46]
 [   6   62]]
```
**Performance Metrics**:

| Metric | Value |
|--------|--------|
| Accuracy | 0.97 |
| ROC-AUC | 0.97+ |
| PR-AUC | 0.84 |
| Precision (Failure) | 0.57 |
| Recall (Failure) | 0.91 |
| F1-score (Failure) | 0.70 |

---

## Model Interpretation

- Successfully detects 91% of machine failures
- Only 6 failures were missed
- False alarms remain low (approximately 2.3%)
- Strong ROC and PR curves confirm excellent class separation

In industrial maintenance scenarios, high recall is prioritized to avoid undetected breakdowns.

---

## Deployment Readiness

Saved a model bundle containing:
- Trained XGBoost model
- Optimized probability threshold
- Feature column order

Saved as:
```text
model_bundle.pkl
```
This allows consistent and reproducible predictions without retraining.

---

## Summary

- Built baseline model
- Implemented ensemble learning (XGBoost)
- Performed hyperparameter tuning
- Optimized classification threshold
- Evaluated using imbalance-aware metrics
- Prepared deployment-ready model


## Team Members

- Fawaz Mufti
- Abdulrahman Alshatri
- Alaa Monshi
- Amjad Al-thobaiti
