import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# Load the dataset
df= pd.read_csv("creditcard.csv")

print("Dataset loaded successfully.")
print("Dataset shape:", df.shape)

X = df.drop('Class', axis=1)
y = df['Class']

#scaling

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

#split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y,
    test_size=0.2, 
    random_state=42,
    stratify=y
    )

# Train the logistic regression model

model = LogisticRegression(class_weight='balanced', max_iter=5000)
model.fit(X_train, y_train)
print("\nModel trained successfully.")

# Evaluate the model
y_pred = model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

# Save the model and scaler
joblib.dump(model, "fraud_model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("\nModel and scaler saved successfully.")