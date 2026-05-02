# PART A: DATA PREPARATION
# Load dataset & summary statistics
import pandas as pd

df = pd.read_csv("kc_house_data.csv")
# Drop unnecessary columns
df = df.drop(['id', 'date'], axis=1)
print(df.head())
print(df.describe())
print(df.info())
# 2. Handle missing values & duplicates
print(df.isnull().sum())

df = df.dropna()  # or fillna()

print("Duplicates:", df.duplicated().sum())
df = df.drop_duplicates()
# 3. Feature Scaling
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_scaled = scaler.fit_transform(df.drop("price", axis=1))
# 4. Train-test split
from sklearn.model_selection import train_test_split

X = df.drop("price", axis=1)
y = df["price"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

print(X_train.shape, X_test.shape)
# 5. Target distribution
import matplotlib.pyplot as plt

plt.hist(df["price"])
plt.title("Price Distribution")
plt.show()
# PART B: EXPLORATORY ANALYSIS
# 6. Scatter plots
plt.scatter(df["sqft_living"], df["price"])
plt.xlabel("sqft_living")
plt.ylabel("price")
plt.show()
# 7. Correlation matrix
import seaborn as sns

corr = df.corr()
sns.heatmap(corr)
# 8. Top features
# Top features:

# sqft_living (strong correlation)
# grade (quality indicator)
# bathrooms
# 9. Outliers
sns.boxplot(df["price"])
# PART C: MODEL TRAINING
# 11. Linear Regression
from sklearn.linear_model import LinearRegression

lr = LinearRegression()
lr.fit(X_train, y_train)
y_pred_lr = lr.predict(X_test)
# 12. Decision Tree
from sklearn.tree import DecisionTreeRegressor

dt = DecisionTreeRegressor()
dt.fit(X_train, y_train)
y_pred_dt = dt.predict(X_test)
# 13. Predicted vs Actual
plt.scatter(y_test, y_pred_lr)
plt.title("Linear Regression")
plt.show()

plt.scatter(y_test, y_pred_dt)
plt.title("Decision Tree")
plt.show()
# 14. Comparison table
results = pd.DataFrame({
    "Actual": y_test,
    "LR_Pred": y_pred_lr,
    "DT_Pred": y_pred_dt
})
print(results.head())
# PART D: EVALUATION
#  17. Metrics
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

print("LR:", mean_squared_error(y_test, y_pred_lr), r2_score(y_test, y_pred_lr))
print("DT:", mean_squared_error(y_test, y_pred_dt), r2_score(y_test, y_pred_dt))
# 18. Residuals
residuals = y_test - y_pred_lr
plt.hist(residuals)
# 21. Cross-validation
from sklearn.model_selection import cross_val_score

scores = cross_val_score(lr, X, y, cv=5)
print(scores.mean(), scores.std())
# Improvement
from sklearn.tree import DecisionTreeRegressor
from sklearn.model_selection import GridSearchCV

model = DecisionTreeRegressor()

params = {'max_depth': [2, 4, 6, 8, 10]}

grid = GridSearchCV(model, params, cv=5, scoring='neg_mean_squared_error')
grid.fit(X_train, y_train)

print("Best depth:", grid.best_params_['max_depth'])