import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import classification_report, accuracy_score
from sklearn.impute import SimpleImputer

# Cargar datos
file_path = "/Users/rodrigo/Documents/Investigacion_UDP/Coeficientes_Ghosh/Análisis y Resultados/Linkages_y_GDP_2022_categorizado.xlsx"
df = pd.read_excel(file_path)

# Quitar filas con GDP_Category vacío
df = df.dropna(subset=["GDP_Category"]).reset_index(drop=True)

# Separar features y target
X_raw = df.drop(columns=["Pais", "GDP_per_capita_2022", "GDP_Category"])
y = df["GDP_Category"]

# Imputar NaN en features con la mediana
imputer = SimpleImputer(strategy="median")
X = pd.DataFrame(imputer.fit_transform(X_raw), columns=X_raw.columns)

# Train/Test split (ahora X e y tienen misma longitud garantizada)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# Entrenar modelo LightGBM
model = LGBMClassifier(
    n_estimators=300,
    learning_rate=0.05,
    random_state=42
)
model.fit(X_train, y_train)

# Evaluación en test set
y_pred = model.predict(X_test)
print("\n=== Classification Report (Test set) ===")
print(classification_report(y_test, y_pred))
print("Test Accuracy:", accuracy_score(y_test, y_pred))

# Cross-validation
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_scores = cross_val_score(model, X, y, cv=cv, scoring="f1_macro")

print("\n=== Stratified 5-Fold Cross Validation (F1 Macro) ===")
print(f"Mean: {cv_scores.mean():.3f} | Std: {cv_scores.std():.3f}")

# Importancia de variables
importances = pd.DataFrame({
    "Sector": X.columns,
    "Importance": model.feature_importances_
}).sort_values(by="Importance", ascending=False)

print("\nTop 10 most important sectors (LightGBM):")
print(importances.head(10))
