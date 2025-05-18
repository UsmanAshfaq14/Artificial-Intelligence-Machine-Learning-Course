# Project 2: Bagging & Random Forest on Customer Churn Data

## Objective  
Learn how Bagging and Random Forest ensembles reduce variance and improve stability by training multiple decision trees and aggregating their outputs.  

## Background  
Bagging (Bootstrap Aggregating) trains multiple models on bootstrap samples of the data and aggregates their predictions to reduce variance and prevent overfitting. :contentReference[oaicite:3]{index=3}  
Random Forest extends bagging by also selecting a random subset of features at each split, which decorrelates the trees and further improves performance. :contentReference[oaicite:4]{index=4}  
Out-of-Bag (OOB) samples—those not selected in a given bootstrap—can serve as a built-in validation set for unbiased error estimation. :contentReference[oaicite:5]{index=5}  

## Dataset (`bagging_rf_dataset.csv`)  
A small synthetic customer churn dataset with columns:  
- **tenure**: months with the service  
- **monthly_charges**: monthly bill amount  
- **churn**: 0 = stayed, 1 = left  

| tenure | monthly_charges | churn |
|-------:|---------------:|------:|
|     12 |            29.5 |     0 |
|     24 |            45.3 |     0 |
|      8 |            70.2 |     1 |
|     30 |            89.7 |     1 |
|     15 |            65.0 |     0 |
|      5 |            80.1 |     1 |
|     20 |            55.5 |     0 |
|     28 |            92.3 |     1 |
|     10 |            60.4 |     0 |
|     18 |            75.8 |     1 |

*(Copy the above into `bagging_rf_dataset.csv` with header.)*

## Steps  
1. **Load** the CSV data.  
2. **Explore** summary statistics and class distribution.  
3. **Split** data into training (75%) and test (25%) sets, stratified by churn.  
4. **Train**:  
   - A single decision tree (baseline).  
   - A bagging ensemble of 30 trees.  
   - A Random Forest with 50 trees.  
5. **Compute** for each model:  
   - Accuracy, precision, recall, F1-score on test set.  
   - OOB error estimate for bagging and Random Forest (if supported).  
6. **Compare** the results in a table.  

## Hints & Tips  
- When bootstrapping, remember sampling **with replacement**.  
- Use stratified splits to maintain churn ratio in train/test.  
- For OOB evaluation, enable the OOB parameter in your library (if available).  
- Plot a bar chart comparing each model’s F1-score.  

## Deliverables  
- A slide deck (5–7 slides) showing:  
  - Data exploration insights (charts).  
  - Model comparison table.  
  - Brief conclusions: which ensemble worked best and why.  

## Evaluation Criteria  
- Correct train/test split and model training.  
- Appropriate use of bootstrap sampling and feature randomness.  
- Clear comparison of metrics and OOB estimates.  
- Insightful interpretation of why ensembles outperform a single tree.  
