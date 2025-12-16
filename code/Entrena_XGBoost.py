import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report
from xgboost import XGBClassifier
import matplotlib.pyplot as plt

# === Cargar archivo con linkages y GDP por país ===
file_path = "/Users/rodrigo/Documents/Investigacion_UDP/Coeficientes_Ghosh/Análisis y Resultados/Linkages_y_GDP_2022_categorizado.xlsx"
df = pd.read_excel(file_path)

# === Selección de columnas relevantes ===
features = [col for col in df.columns if col.startswith("D")]  # Ej: D01, D17T18, etc.
X = df[features]
y = df["GDP_Category"]

# Filtrar registros válidos
X = X[y.notna()]
y = y[y.notna()]

# Codificar etiquetas
le = LabelEncoder()
y_encoded = le.fit_transform(y)

# Separar datos
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, stratify=y_encoded, test_size=0.2, random_state=42)

# === Entrenar modelo XGBoost ===
model = XGBClassifier(n_estimators=200, use_label_encoder=False, eval_metric="mlogloss", random_state=42)
model.fit(X_train, y_train)

# === Evaluar desempeño ===
y_pred = model.predict(X_test)
print("\n=== Classification Report ===")
print(classification_report(y_test, y_pred, target_names=le.classes_))

# === Importancia de variables ===
importances = model.feature_importances_
importance_df = pd.DataFrame({
    "Sector": features,
    "Importance": importances
}).sort_values(by="Importance", ascending=False)

print("\nTop 10 sectores más importantes:")
print(importance_df.head(10))

# === Gráfico de importancia ===
plt.figure(figsize=(10, 6))
plt.barh(importance_df.head(10)['Sector'], importance_df.head(10)['Importance'])
plt.xlabel("Importance")
plt.title("Top 10 Important Sectors - XGBoost Model")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()
