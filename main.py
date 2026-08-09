import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# Load Dataset
df = pd.read_csv("customer_churn.csv")

# Remove unwanted columns
df = df.drop([
    'CustomerID',
    'Count',
    'Country',
    'State',
    'Lat Long',
    'City',
    'Zip Code',
    'Latitude',
    'Longitude',
    'Churn Label',
    'Churn Score',
    'Churn Reason'
], axis=1)

# Convert Total Charges to numeric
df['Total Charges'] = pd.to_numeric(df['Total Charges'], errors='coerce')
df['Total Charges'] = df['Total Charges'].fillna(df['Total Charges'].mean())

# Encode categorical columns
categorical_cols = df.select_dtypes(include=['object', 'string']).columns
df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

# Features and Target
X = df.drop("Churn Value", axis=1)
y = df["Churn Value"]

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Logistic Regression Model
model = LogisticRegression(max_iter=1000)

# Train Model
model.fit(X_train, y_train)
joblib.dump(model, "churn_model.pkl")
joblib.dump(X.columns.tolist(), "features.pkl")
model.fit(X_train, y_train)

joblib.dump(model, "churn_model.pkl")
joblib.dump(X.columns.tolist(), "features.pkl")

# Prediction
y_pred = model.predict(X_test)

# Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)

from sklearn.metrics import confusion_matrix

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

from sklearn.metrics import classification_report

print("\nClassification Report:")
print(classification_report(y_test, y_pred))