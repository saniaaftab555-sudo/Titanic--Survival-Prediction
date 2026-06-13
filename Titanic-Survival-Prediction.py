# =============================================================
#  Titanic Survival Prediction - Logistic Regression
# =============================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
)

# ── 1. LOAD DATA ──────────────────────────────────────────────
df = pd.read_csv(r'C:\Users\ASUS\OneDrive\Desktop\CodSoft\Titanic-Dataset.csv')

if df.empty:
    raise ValueError("CSV file is empty! Please re-download the Titanic dataset.")

print("✅ Dataset loaded successfully!")
print(f"   Rows: {df.shape[0]}  |  Columns: {df.shape[1]}\n")
print(df.head())

# ── 2. EXPLORE DATA ───────────────────────────────────────────
print("\n--- Dataset Info ---")
print(df.info())

print("\n--- Missing Values ---")
print(df.isnull().sum())

# ── 3. CLEAN DATA ─────────────────────────────────────────────
# Fill missing Age with median
df['Age'] = df['Age'].fillna(df['Age'].median())

# Fill missing Embarked with mode
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

# Drop Cabin (too many missing values) and unused columns
df.drop(columns=['Cabin', 'Name', 'Ticket', 'PassengerId'], inplace=True)

# Encode categorical columns
df['Sex'] = df['Sex'].map({'male': 0, 'female': 1})
df['Embarked'] = df['Embarked'].map({'S': 0, 'C': 1, 'Q': 2})

print("\n--- Missing Values After Cleaning ---")
print(df.isnull().sum())

# ── 4. VISUALISATIONS ─────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(15, 5))
fig.suptitle("Titanic - Exploratory Data Analysis", fontsize=14, fontweight='bold')

# Survival count
sns.countplot(x='Survived', data=df, ax=axes[0], palette='Set2')
axes[0].set_title("Survival Count")
axes[0].set_xticklabels(['Did Not Survive', 'Survived'])

# Survival by Sex
sns.countplot(x='Sex', hue='Survived', data=df, ax=axes[1], palette='Set1')
axes[1].set_title("Survival by Sex")
axes[1].set_xticklabels(['Male', 'Female'])
axes[1].legend(title='Survived', labels=['No', 'Yes'])

# Survival by Pclass
sns.countplot(x='Pclass', hue='Survived', data=df, ax=axes[2], palette='Set3')
axes[2].set_title("Survival by Passenger Class")
axes[2].legend(title='Survived', labels=['No', 'Yes'])

plt.tight_layout()
plt.show()

# Age distribution
plt.figure(figsize=(8, 4))
sns.histplot(data=df, x='Age', hue='Survived', bins=30, kde=True, palette='coolwarm')
plt.title("Age Distribution by Survival")
plt.tight_layout()
plt.show()

# ── 5. FEATURE SELECTION ──────────────────────────────────────
FEATURES = ['Pclass', 'Sex', 'Age', 'SibSp', 'Parch', 'Fare', 'Embarked']

X = df[FEATURES]
y = df['Survived']

# ── 6. TRAIN / TEST SPLIT ─────────────────────────────────────
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(f"\nTraining samples : {len(X_train)}")
print(f"Testing  samples : {len(X_test)}")

# ── 7. FEATURE SCALING ────────────────────────────────────────
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# ── 8. TRAIN MODEL ────────────────────────────────────────────
model = LogisticRegression(max_iter=1000, random_state=42)
model.fit(X_train_scaled, y_train)
print("\n✅ Model trained successfully!")

# ── 9. EVALUATE MODEL ─────────────────────────────────────────
y_pred = model.predict(X_test_scaled)

accuracy = accuracy_score(y_test, y_pred)
print(f"\n📊 Model Accuracy : {accuracy * 100:.2f}%")

print("\n--- Classification Report ---")
print(classification_report(y_test, y_pred, target_names=['Did Not Survive', 'Survived']))

# Confusion Matrix
plt.figure(figsize=(5, 4))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=['Did Not Survive', 'Survived'],
    yticklabels=['Did Not Survive', 'Survived'],
)
plt.title("Confusion Matrix")
plt.ylabel("Actual")
plt.xlabel("Predicted")
plt.tight_layout()
plt.show()

# ── 10. PREDICT FOR A NEW PASSENGER ──────────────────────────
# Format: [Pclass, Sex (0=male/1=female), Age, SibSp, Parch, Fare, Embarked]
# Example: 1st-class female, age 25, no siblings/parents, fare=100, embarked at S

new_passenger = pd.DataFrame(
    [[1, 1, 25, 0, 0, 100.0, 0]],
    columns=FEATURES,
)

new_passenger_scaled = scaler.transform(new_passenger)
prediction    = model.predict(new_passenger_scaled)
probability   = model.predict_proba(new_passenger_scaled)[0]

print("\n── New Passenger Prediction ──────────────────")
print(f"   Pclass  : {new_passenger['Pclass'].values[0]}")
print(f"   Sex     : {'Female' if new_passenger['Sex'].values[0] == 1 else 'Male'}")
print(f"   Age     : {new_passenger['Age'].values[0]}")
print(f"   Fare    : ${new_passenger['Fare'].values[0]:.2f}")

if prediction[0] == 1:
    print(f"\n✅ Passenger SURVIVED  (confidence: {probability[1]*100:.1f}%)")
else:
    print(f"\n❌ Passenger Did NOT Survive  (confidence: {probability[0]*100:.1f}%)")
