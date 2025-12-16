import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt
from lightgbm import LGBMClassifier

# === 1. Cargar dataset ===
file_path = "/Users/rodrigo/Documents/Investigacion_UDP/Coeficientes_Ghosh/Análisis y Resultados/Linkages_y_GDP_2022_categorizado.xlsx"
df = pd.read_excel(file_path)

# Selección de variables predictoras y target
features = [col for col in df.columns if col.startswith("D")]
X = df[features]
y = df["GDP_Category"]

# Filtrar filas válidas
X = X[y.notna()]
y = y[y.notna()]

# Codificar categorías
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# === 2. Split entrenamiento/test ===
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, stratify=y_encoded, test_size=0.2, random_state=42
)

# === 3. Entrenar modelo LightGBM ===
model = LGBMClassifier(
    n_estimators=300,
    random_state=42,
    boosting_type="gbdt",
    objective="multiclass",
    num_class=3
)
model.fit(X_train, y_train)

# === 4. Evaluación en test ===
y_pred = model.predict(X_test)
print("\n=== Classification Report (Test set) ===")
print(classification_report(y_test, y_pred, target_names=le.classes_))

# === 5. Matriz de confusión ===
cm = confusion_matrix(y_test, y_pred, labels=model.classes_)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=le.classes_)
disp.plot(cmap="Blues", values_format="d")
plt.title("Confusion Matrix - LightGBM")
plt.show()

# === 6. Validación cruzada estratificada (F1 Macro) ===
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(model, X, y_encoded, cv=cv, scoring="f1_macro")
print(f"\n=== Stratified 5-Fold Cross Validation (F1 Macro) ===")
print(f"Mean: {cv_scores.mean():.3f} | Std: {cv_scores.std():.3f}")

# === 7. Importancia global de variables ===
importances = model.feature_importances_
importance_df = pd.DataFrame({
    "Sector": features,
    "Importance": importances
}).sort_values(by="Importance", ascending=False)

print("\nTop 10 most important sectors (LightGBM):")
print(importance_df.head(10))

plt.figure(figsize=(10,6))
plt.barh(importance_df.head(10)["Sector"], importance_df.head(10)["Importance"])
plt.xlabel("Importance")
plt.title("Top 10 Important Sectors - LightGBM")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()
