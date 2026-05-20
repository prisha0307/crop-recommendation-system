import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
import os

df = pd.read_csv('Crop_recommendation.csv')
print("Dataset Shape:", df.shape)
print("Columns:", list(df.columns))
print("\nClass Distribution:")
print(df['label'].value_counts())
print("\nMissing Values:")
print(df.isnull().sum())

X = df[['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']].values
y = df['label'].values

scaler = MinMaxScaler()
X_scaled = scaler.fit_transform(X)
with open('scaler.pkl', 'wb') as f:
    pickle.dump(scaler, f)
print("\nScaler saved to scaler.pkl")

X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTraining samples: {len(X_train)}")
print(f"Testing samples: {len(X_test)}")

models = {
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    'Naive Bayes': GaussianNB(),
    'Decision Tree': DecisionTreeClassifier(random_state=42),
}

results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    results[name] = acc
    print(f"\n{'='*50}")
    print(f"Model: {name}")
    print(f"Accuracy: {acc*100:.2f}%")
    print(classification_report(y_test, y_pred))

rf_model = models['Random Forest']
with open('model.pkl', 'wb') as f:
    pickle.dump(rf_model, f)
print("\nRandom Forest model saved to model.pkl")

os.makedirs('plots', exist_ok=True)
y_pred_rf = rf_model.predict(X_test)
cm = confusion_matrix(y_test, y_pred_rf, labels=rf_model.classes_)
plt.figure(figsize=(18, 16))
sns.heatmap(cm, annot=True, fmt='d', xticklabels=rf_model.classes_, yticklabels=rf_model.classes_, cmap='Blues')
plt.title('Confusion Matrix - Random Forest')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.savefig('plots/confusion_matrix.png', dpi=150)
plt.close()

plt.figure(figsize=(8, 5))
names = list(results.keys())
accs = [results[n] * 100 for n in names]
colors = ['#1F4E79', '#2196F3', '#90CAF9']
plt.bar(names, accs, color=colors)
plt.ylim(95, 100)
plt.ylabel('Accuracy (%)')
plt.title('Model Comparison - Test Accuracy')
for i, v in enumerate(accs):
    plt.text(i, v + 0.05, f'{v:.2f}%', ha='center', fontweight='bold')
plt.tight_layout()
plt.savefig('plots/model_comparison.png', dpi=150)
plt.close()
print("\nAll plots saved to plots/ directory.")
print("Training complete.")