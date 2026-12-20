import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

# 1. Load dataset
df = pd.read_csv("StudentsPerformance.csv")

# Create a target column: math score (or average score as performance_index)
# Here we predict 'math score' using the other features
target_col = "math score"
X = pd.get_dummies(df.drop(columns=[target_col]), drop_first=True)
y = df[target_col]

# 2. Split data into train (80%) and test (20%) sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 3. Apply Linear Regression
model = LinearRegression()
model.fit(X_train, y_train)

# 4. Predict on the test set
y_pred = model.predict(X_test)

# 5. Evaluate accuracy (R^2 and MAE)
r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)

print(f"R^2 Score: {r2:.4f}")
print(f"MAE: {mae:.4f}")

# 6. Visualize Actual vs Predicted scores
plt.figure(figsize=(7, 5))
sns.scatterplot(x=y_test, y=y_pred, alpha=0.7)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--")
plt.xlabel("Actual Math Score")
plt.ylabel("Predicted Math Score")
plt.title(f"Actual vs Predicted (R² = {r2:.4f}, MAE = {mae:.4f})")
plt.tight_layout()
plt.savefig("actual_vs_predicted.png")
plt.show()