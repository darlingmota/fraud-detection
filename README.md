# Credit Card Fraud Detection

Comparing two machine learning classifiers for spotting fraudulent credit card transactions. The catch is that fraud is really rare in this data (about 0.17% of transactions), so a big part of the project is dealing with class imbalance and picking metrics that actually mean something.

## Dataset

[Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) from Kaggle. 284,807 transactions made by European cardholders over two days in 2013. Most features (V1 to V28) are PCA components for privacy, plus `Time`, `Amount` and the `Class` label (1 = fraud).

The CSV isn't in the repo because of its size. Download `creditcard.csv` and put it in `data/`.

## What's in here

```
data/        dataset goes here (not tracked)
notebooks/   main notebook with all the code
report/      write-up
slides/      presentation
```

## Approach

- Explore the data and look at the class imbalance
- Clean it up, scale `Time` and `Amount`, stratified train/test split
- Handle the imbalance on the training set only (class weights / SMOTE)
- Train and tune two classifiers
- Compare them using precision, recall, F1 and PR-AUC rather than accuracy

## Running it

```
conda create -n fraud python=3.11 -y
conda activate fraud
pip install -r requirements.txt
jupyter notebook
```

Then open the notebook in `notebooks/`.
