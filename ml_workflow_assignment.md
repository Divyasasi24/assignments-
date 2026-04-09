# ML Workflow Assignment

## Task 1: Label Identification and Data Leakage

**Label (Target Variable):** `repeat_purchase_flag`

> This is the label because it directly represents the outcome we are trying to predict — whether a customer will make a repeat purchase within 30 days — making it the dependent variable the model learns to classify.

**Column that introduces Data Leakage:** `discount_used_on_repeat_order`

> This column leaks future information into training because it records the discount applied *on* the repeat purchase itself — data that would only exist *after* the target event has already occurred, meaning the model would be trained on information it cannot possibly have at prediction time.

---

## Task 2: Two Critical ML Workflow Steps Before Model Training

### Step 1: Exploratory Data Analysis (EDA)

Before training any model, EDA should be performed to understand the distribution of features, detect missing values, identify outliers, and check for class imbalance in the target variable (`repeat_purchase_flag`). Skipping this step risks feeding a gradient boosting model noisy or imbalanced data, which can lead to misleading accuracy metrics and a model that fails to generalise — for example, if 95% of customers did *not* make a repeat purchase, a model that always predicts 0 would appear 95% accurate while being completely useless.

### Step 2: Baseline Model Establishment

A simple baseline model — such as logistic regression or even a majority-class predictor — should be built and evaluated before jumping to gradient boosting. This provides a performance benchmark so the team can objectively measure whether the added complexity of a gradient boosting model actually delivers meaningful improvement; without a baseline, there is no way to know if the sophisticated model is genuinely learning signal or simply overfitting to noise.
