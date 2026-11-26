"""
entrenar.py
Entrena un RandomForestClassifier para predecir el estado de la maquinaria
(0 = Normal, 1 = Preventivo, 2 = Fallo Crítico) y lo exporta como .pkl
"""
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# 1. Leer el dataset y limpiar nulos
df = pd.read_csv("sensores_planta.csv")
df = df.dropna()
print(f"📄 Registros cargados (sin nulos): {len(df)}")

# 2. Separar variables de entrada (X) y variable objetivo (y)
FEATURES = ["temperatura_c", "vibracion_mms", "horas_operacion", "presion_psi"]
X = df[FEATURES]
y = df["estado"]

# 3. Dividir 80% entrenamiento / 20% prueba
#    stratify=y asegura que en la prueba haya registros de los 3 estados
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 4. Entrenar el modelo
modelo = RandomForestClassifier(n_estimators=100, random_state=42)
modelo.fit(X_train, y_train)

# 5. Evaluar precisión
y_pred = modelo.predict(X_test)
precision = accuracy_score(y_test, y_pred)
print(f"🎯 Precisión del modelo (Accuracy): {precision * 100:.2f}%")

if precision < 0.80:
    print("⚠️ La precisión es menor al 80%. Revisa el dataset.")

# 6. Exportar el modelo
joblib.dump(modelo, "modelo_mantenimiento.pkl")
print("💾 Modelo guardado como modelo_mantenimiento.pkl")
