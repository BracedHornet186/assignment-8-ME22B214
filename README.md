# DA5401 A8 — Ensemble Learning for Complex Regression Modeling on Bike Share Data
**Author:** Yash Purswani\
**Roll Number:** ME22B214

## Overview
This project explores **Ensemble Learning** techniques — **Bagging**, **Boosting**, and **Stacking** — to predict hourly bike rental counts using the **Bike Sharing Demand** dataset.  
The objective is to demonstrate how ensemble methods reduce **bias** and **variance**, and how combining diverse models improves predictive performance compared to individual learners.

## Dataset
**Source:** [UCI Machine Learning Repository — Bike Sharing Dataset](https://archive.ics.uci.edu/ml/datasets/bike+sharing+dataset)

**File Used:** `hour.csv`  
**Target Variable:** `cnt` — total count of rented bikes (hourly basis)

**Key Features:**
- `season`, `mnth`, `hr`, `weekday`, `weathersit` — categorical variables  
- `temp`, `atemp`, `hum`, `windspeed` — continuous variables  
- `holiday`, `workingday` — binary indicators  

## Project Structure
The project is organized into four main parts as per the assignment guidelines:

### **Part A: Data Preprocessing and Baseline**
- Dropped irrelevant columns (`instant`, `dteday`, `casual`, `registered`)
- One-Hot Encoded categorical features
- Trained baseline models:
  - **Decision Tree Regressor** (`max_depth=6`)
  - **Linear Regression**
- Evaluated using **RMSE** and selected the best as the baseline.

### **Part B: Bagging and Boosting**
- **Bagging Regressor:** Reduces variance by averaging multiple Decision Trees.
- **Gradient Boosting Regressor:** Reduces bias through sequential learning.
- Compared RMSEs to analyze variance and bias effects.

### **Part C: Stacking Ensemble**
- Implemented **Stacking Regressor** combining:
  - Base Learners (Level-0): `KNeighborsRegressor`, `BaggingRegressor`, `GradientBoostingRegressor`
  - Meta-Learner (Level-1): `Ridge Regression`
- Demonstrated how stacking optimally blends diverse models for superior accuracy.

### **Part D: Final Analysis**
- Compared all models using a **summary table** and **bar chart visualization**.
- Discussed the **bias-variance trade-off** and reasons behind stacking’s superior performance.

## Results Summary

| Model                         | Description                       | RMSE   |
|-------------------------------|-----------------------------------|--------|
| Decision Tree / Linear (Best) | Baseline Single Model             | 100.45 |
| Bagging Regressor             | Variance Reduction                | 111.99 |
| Gradient Boosting Regressor   | Bias Reduction                    | 48.99  |
| XGBoost Regressor             | Bias Reduction                    | 41.53  |
| Stacking Regressor            | Combined Optimization (Best)      | 41.29  |

## Key Insights
- **Bagging** stabilized predictions by reducing overfitting (variance reduction).  
- **Boosting** significantly improved accuracy by addressing residual bias.  
- **Stacking** achieved the best performance by combining model diversity and optimizing the bias–variance trade-off.

## Tools and Libraries
- Python 3.x
- Libraries: `numpy`, `pandas`, `scikit-learn`, `matplotlib`

### How to Run  
1. Install required libraries:  
   ```bash
   pip install pandas numpy scikit-learn matplotlib
2. Place `hour.csv` in the working directory
3. Open the notebook:
    ```bash
    jupyter notebook ME22B214_A8.ipynb
4. Run all cells to reproduce results.
