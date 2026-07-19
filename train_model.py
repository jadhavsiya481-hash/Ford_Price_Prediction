import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression

df = pd.read_csv("ford (1).csv")
X = df.drop(["price"], axis=1)
y = df["price"]

X = df.drop("price", axis=1)
y = df["price"]

X = pd.get_dummies(X)

joblib.dump(X.columns.tolist(), "columns.pkl")

numerical_columns = [
    "year",
    "mileage",
    "tax",
    "mpg",
    "engineSize"
]

scaler = StandardScaler()
X[numerical_columns] = scaler.fit_transform(X[numerical_columns])

joblib.dump(scaler, "scaler.pkl")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

joblib.dump(model, "LR_model.pkl")

print("Training Completed")