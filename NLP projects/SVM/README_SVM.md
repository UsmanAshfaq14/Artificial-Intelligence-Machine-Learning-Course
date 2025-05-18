# Project 1: SVM Classification on Synthetic Data

## Objective  
Apply a linear Support Vector Machine (SVM) to a small two-dimensional dataset to learn how SVM finds the optimal separating hyperplane for classification.  

## Background  
Support Vector Machines (SVM) are supervised learning models used for classification and regression tasks. :contentReference[oaicite:0]{index=0}  
The SVM algorithm finds the decision boundary (hyperplane) that maximizes the margin between classes to improve generalization. :contentReference[oaicite:1]{index=1}  
By using kernel functions, SVMs can handle both linear and non-linear classification problems. :contentReference[oaicite:2]{index=2}  

## Dataset (`svm_dataset.csv`)  
A simple CSV with three columns:  
- **feature1**, **feature2**: two numeric features  
- **label**: binary class (0 or 1)  

| feature1 | feature2 | label |
|---------:|---------:|------:|
|      1.0 |      2.1 |     0 |
|      2.0 |      1.9 |     0 |
|      3.2 |      3.0 |     0 |
|      4.1 |      4.2 |     1 |
|      5.0 |      4.8 |     1 |
|      6.1 |      5.9 |     1 |
|      2.5 |      2.7 |     0 |
|      3.8 |      3.5 |     0 |
|      4.5 |      5.1 |     1 |
|      5.5 |      5.0 |     1 |

*(Copy the above into `svm_dataset.csv` with header.)*

## Steps  
1. **Load the dataset** into a DataFrame or array.  
2. **Visualize** the points on a 2D scatter plot, coloring by label.  
3. **Split** the data into training (80%) and test (20%) sets.  
4. **Train** a linear SVM classifier on the training set.  
5. **Predict** labels for the test set.  
6. **Evaluate** performance using accuracy, precision, and recall.  

## Hints & Tips  
- When visualizing, clearly mark the two classes (e.g., different markers or colors).  
- Ensure the training/testing split is random but reproducible (set a random seed).  
- Try plotting the learned decision boundary on the scatter plot.  
- If performance seems poor, check for data scaling needs (SVMs are sensitive to feature scales).  

## Deliverables  
- A brief report (1-2 pages) including:  
  - Scatter plot with decision boundary.  
  - Table of evaluation metrics (accuracy, precision, recall).  
  - A short discussion:  
    - Why SVM margin maximization matters.  
    - Any challenges faced (e.g., overlapping points).  

## Evaluation Criteria  
- Correct implementation of train/test split and SVM fitting.  
- Clear, correctly labeled visualizations.  
- Accurate computation and interpretation of metrics.  
- Quality of discussion demonstrating conceptual understanding.  
