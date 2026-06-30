import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt

df = pd.read_csv("patients_drugs_600.csv")

le_Sex = LabelEncoder()
le_BP = LabelEncoder()
le_Age = LabelEncoder()
le_Chol = LabelEncoder()
le_Drug = LabelEncoder()

df["Sex"] = le_Sex.fit_transform(df["Sex"])
df["BP"] = le_BP.fit_transform(df["BP"])
df["Age"] = le_Age.fit_transform(df["Age"])
df["Cholesterol"] = le_Chol.fit_transform(df["Cholesterol"])
df["Drug"] = le_Drug.fit_transform(df["Drug"])

X = df[["Age", "Sex", "BP", "Cholesterol", "Na_to_K"]]
y = df["Drug"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

best_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=6,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=42,
)

best_model.fit(X_train, y_train)

y_pred = best_model.predict(X_test)

print("=" * 50)
print("Final Random Forest Results")
print("=" * 50)
print(f"Accuracy: {accuracy_score(y_test, y_pred):.3f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=le_Drug.classes_))

print("\nFeature Importance:")
features = ["Age", "Sex", "BP", "Cholesterol", "Na_to_K"]
importances = best_model.feature_importances_

for f, i in zip(features, importances):
    print(f"  {f}: {i:.3f}")

plt.figure(figsize=(8, 5))
plt.bar(features, importances, color="skyblue")
plt.title("Feature Importance for Drug Prediction")
plt.xlabel("Features")
plt.ylabel("Importance")
plt.show()

train_pred = best_model.predict(X_train)
train_acc = accuracy_score(y_train, train_pred)

print(f"\nTraining Accuracy: {train_acc:.3f}")
print(f"Testing Accuracy: {accuracy_score(y_test, y_pred):.3f}")
print(f"Difference: {(train_acc - accuracy_score(y_test, y_pred)) * 100:.1f}%")
