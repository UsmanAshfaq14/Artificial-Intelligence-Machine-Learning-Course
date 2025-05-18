# Project 3: Boosting with AdaBoost on Credit Scoring Data

## Objective  
Implement an AdaBoost ensemble on a small credit scoring dataset to understand how sequential boosting focuses on hard cases.  

## Background  
Boosting builds models sequentially, where each new model focuses on correcting the errors made by the previous ensemble. :contentReference[oaicite:6]{index=6}  
AdaBoost (Adaptive Boosting) adaptively reweights training examples so that subsequent weak learners focus on the hardest-to-classify instances. :contentReference[oaicite:7]{index=7}  
Although original base learners are weak (e.g., simple decision stumps), the combined model becomes a strong classifier. :contentReference[oaicite:8]{index=8}  

## Dataset (`boosting_dataset.csv`)  
A simple credit scoring dataset with:  
- **age**: customer age in years  
- **income**: annual income (in \$10K)  
- **default**: 0 = no default, 1 = default  

| age | income | default |
|----:|-------:|--------:|
|  25 |   30.0 |       0 |
|  40 |   50.5 |       0 |
|  22 |   28.4 |       1 |
|  35 |   45.2 |       0 |
|  29 |   38.1 |       1 |
|  50 |   65.0 |       0 |
|  33 |   42.3 |       0 |
|  27 |   33.7 |       1 |
|  45 |   55.4 |       0 |
|  30 |   40.0 |       1 |

*(Copy the above into `boosting_dataset.csv` with header.)*

## Steps  
1. **Load** the CSV into your chosen environment.  
2. **Inspect** class balance and feature correlations.  
3. **Split** into training (70%) and test (30%) sets with stratification on default.  
4. **Train**:  
   - A baseline decision stump (depth=1).  
   - An AdaBoost ensemble of 40 stumps.  
5. **Evaluate** on the test set: accuracy, precision, recall, F1-score.  
6. **Analyze** how the weight distribution on samples evolves over rounds (optional: print or plot sample weights after certain iterations).  

## Hints & Tips  
- Ensure you enable the `estimator` parameter for your AdaBoost implementation if needed.  
- Monitor training error vs. round number to see how boosting improves fit.  
- Check for overfitting by comparing training vs. test error trends.  

## Deliverables  
- A short notebook or script outline (no full code) describing:  
  - Dataset inspection results.  
  - Parameter settings for AdaBoost.  
  - A table of test metrics.  
  - A brief discussion of how sample weighting helps focus on difficult cases.  

## Evaluation Criteria  
- Correct sequential training of AdaBoost.  
- Proper computation of evaluation metrics.  
- Quality of insights: Did boosting improve over the stump? How?  
- Understanding of sample weight adaptation in boosting.  
