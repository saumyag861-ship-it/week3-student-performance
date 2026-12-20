# Predict Student Performance — Linear Regression

Week 3 project for **Data Science with Python (Machine Learning Introduction)**.  
This project builds a Scikit-Learn **Linear Regression** model to predict student exam scores and evaluates it using **R²** and **MAE**.

## Dataset
* **File:** `StudentsPerformance.csv`
* **Columns:** `gender`, `race/ethnicity`, `parental level of education`, `lunch`, `test preparation course`, `math score`, `reading score`, `writing score`
* **Missing Values:** None (`0` across all columns)
* **Note:** While the Week 3 presentation references `Hours_studied`, `Previous_scores`, `Sleep_hours`, `sample_question_papers_practiced`, and `performance_index`, this implementation applies the same Linear Regression workflow to `StudentsPerformance.csv` with `math score` as the target variable.

## Methodology
1. Loaded the dataset with `pandas` and checked for missing values.
2. One-hot encoded categorical features using `pd.get_dummies(..., drop_first=True)`.
3. Split the data into **80% training / 20% testing** (`random_state=42`).
4. Trained a **Linear Regression** model (`sklearn.linear_model.LinearRegression`).
5. Evaluated predictions on the test set with **R² Score** and **Mean Absolute Error (MAE)**.
6. Saved an **Actual vs Predicted** scatter plot (`actual_vs_predicted.png`).

## Results
* **R² Score:** `0.8804` (explains ~88% of the variance in math scores)
* **MAE:** `4.2148` (average prediction error of ~4.21 points)

![Actual vs Predicted Math Scores](actual_vs_predicted.png)

## How to Run
```bash
pip install pandas scikit-learn matplotlib seaborn
python main.py