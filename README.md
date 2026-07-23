# Salary Prediction using Polynomial Regression

AI-ML Assignment 3

## Objective

Build a Polynomial Regression model that predicts an employee's salary based on their position level, given that salary grows non-linearly with level.

## Dataset Link

[Position Salaries Dataset — Kaggle](https://www.kaggle.com/datasets/akram24/position-salaries)

> The dataset is not included in this repository. Download it from the Kaggle link above and place `Position_Salaries.csv` in the project root before running the notebook.

## Libraries Used

- `pandas` — data loading and preprocessing
- `numpy` — numerical operations
- `matplotlib` — plotting (scatter plot + polynomial curve)
- `scikit-learn` — train/test split, PolynomialFeatures, Linear Regression, evaluation metrics

## Methodology

1. **Data Understanding** — Loaded the dataset with Pandas, inspected the first 5 records, and identified:
   - Input feature: `Level`
   - Target: `Salary`
   - `Position` is a text label mapped 1-to-1 with `Level`, so it isn't used as a model input.
   - Reviewed dataset info and summary statistics.
2. **Data Preprocessing**
   - Verified there were no missing values.
   - Selected `Level` as the feature and `Salary` as the target.
   - Split the data into 80% training and 20% testing (`random_state=42`) — note the dataset has only 10 rows, so the test set is just 2 points.
3. **Model Development** — Transformed `Level` with `PolynomialFeatures(degree=3)` and trained a Linear Regression model on the transformed features, then predicted salaries on the test set.
4. **Model Evaluation** — Scored predictions with MAE, MSE, and R², and plotted the original data against the fitted polynomial curve.

## Results

| Metric | Value |
|---|---|
| MAE | 70,635.25 |
| MSE | 6,263,853,282.86 |
| R² Score | 0.8763 |

**Position Level vs Salary — Polynomial Curve**

![Polynomial Regression Curve](poly_regression_curve.png)

**Observations**

1. The degree-3 polynomial curve tracks the sharp, exponential-looking jump in salary at higher levels (especially Levels 9–10) far better than a straight line could, giving a strong R² of ~0.88 despite the tiny test set.
2. The relationship between level and salary is clearly non-linear — salary roughly doubles or more with each step at senior levels, which a simple linear model would badly under-predict at the top end.
3. With only 10 rows total, the 2-point test set makes MAE/MSE/R² quite sensitive to which points happen to fall into the test split — these numbers should be read as indicative, not statistically robust.

## Conclusion

This project built a Polynomial Regression model (degree 3) to predict employee salary from position level, since the two variables show a clearly non-linear, accelerating relationship rather than a straight-line one. On the test split, the model achieved an R² of about 0.88, with an MAE of roughly 70,635 and MSE of roughly 6.26 billion — driven mostly by the very large salary values at the highest levels.

The key finding is that salary grows much faster than linearly with position level, especially from Level 8 upward (Senior Partner, C-level, CEO), where a simple straight-line fit would consistently under-predict senior salaries and over-predict junior ones.

**Linear vs Polynomial Regression:** Linear Regression fits a single straight line `y = b0 + b1*x`, assuming a constant rate of change between the feature and target. Polynomial Regression instead fits `y = b0 + b1*x + b2*x^2 + ... + bn*x^n`, allowing the fitted curve to bend and capture accelerating or decelerating trends.

**Advantage for this dataset:** Because salary rises sharply and non-uniformly across levels, Polynomial Regression can bend to follow that curve closely, whereas Linear Regression is structurally incapable of capturing that acceleration no matter how it's fit.
