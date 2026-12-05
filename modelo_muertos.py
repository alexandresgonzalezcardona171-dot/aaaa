"""
Modelo sencillo: probabilidad de que un incidente de tránsito en Medellín tenga muertos
según clase de incidente, hora y lugar.

Uso:  python modelo_muertos.py ruta/a/vias_incidentes_2015_2019.csv
Requiere: pip install pandas scikit-learn
"""
import sys
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, brier_score_loss
from sklearn.model_selection import cross_val_predict, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# ---------------------------------------------------------------- Paso 1: cargar
ruta = sys.argv[1] if len(sys.argv) > 1 else "vias_incidentes_2015_2019.csv"
df = pd.read_csv(ruta)
df["y"] = (df["hubo_muertos"] == "SI").astype(int)   # variable objetivo 0/1
# OJO: NO usar 'gravedad' como predictor: es la misma información que 'hubo_muertos'.

# ---------------------------------------------------------------- Paso 2: preparar variables
# Hora en franjas de 4 horas (más estable que 24 categorías sueltas)
df["franja"] = pd.cut(df["hora"], bins=[-1, 3, 7, 11, 15, 19, 23],
                      labels=["00-03", "04-07", "08-11", "12-15", "16-19", "20-23"]).astype(str)
# Lugar geográfico: comuna (los corregimientos son pocos casos, el modelo los suaviza)
# Tipo de vía ('lugar'): en 2015-2018 está vacío en TODOS los incidentes con muertos
# y lleno en todos los demás -> es un artefacto de registro, no un predictor real.
# Por eso solo lo usamos en el modelo B, con datos de 2019.
df["tipo_via"] = df["lugar"].fillna("(vacío)")

def modelo(cols):
    return Pipeline([
        ("onehot", ColumnTransformer([("cat", OneHotEncoder(handle_unknown="ignore"), cols)])),
        ("logit", LogisticRegression(C=1.0, max_iter=2000)),   # C=1: regularización suave
    ])

def evaluar(nombre, y, p):
    print(f"{nombre:<45} AUC={roc_auc_score(y, p):.3f}  Brier={brier_score_loss(y, p):.5f}  "
          f"prob. media={p.mean():.4f}  tasa real={y.mean():.4f}")

# ---------------------------------------------------------------- Paso 3: modelo A (2015-2018 -> 2019)
cols_A = ["clase_incidente", "franja", "comuna"]
train = df[df["anio"] <= 2018]
test = df[df["anio"] == 2019]

print("\n=== Modelo A: clase + franja + comuna, entrena 2015-2018, prueba en 2019 ===")
base = modelo(["clase_incidente"]).fit(train, train["y"])
evaluar("Solo clase (línea base)", test["y"], base.predict_proba(test)[:, 1])
mA = modelo(cols_A).fit(train, train["y"])
pA = mA.predict_proba(test)[:, 1]
evaluar("Clase + franja + comuna", test["y"], pA)

# Calibración: ¿las probabilidades predichas se parecen a lo que pasó?
cal = pd.DataFrame({"p": pA, "y": test["y"].values})
cal["grupo"] = pd.qcut(cal["p"].rank(method="first"), 10, labels=False) + 1
print("\nCalibración por deciles de riesgo (2019):")
print(cal.groupby("grupo").agg(n=("y", "size"), muertos=("y", "sum"),
                               prob_predicha=("p", "mean"), tasa_real=("y", "mean")).round(4))

# ---------------------------------------------------------------- Paso 4: modelo B (solo 2019, con tipo de vía)
print("\n=== Modelo B: + tipo de vía, solo 2019, validación cruzada 5 particiones ===")
d19 = df[df["anio"] == 2019]
cv = StratifiedKFold(5, shuffle=True, random_state=0)
for cols in (cols_A, cols_A + ["tipo_via"]):
    p = cross_val_predict(modelo(cols), d19, d19["y"], cv=cv, method="predict_proba")[:, 1]
    evaluar(" + ".join(cols), d19["y"], p)

# ---------------------------------------------------------------- Paso 5: usar el modelo
mFinal = modelo(cols_A).fit(df, df["y"])        # reentrenar con los 5 años
ejemplos = pd.DataFrame([
    {"clase_incidente": "Atropello", "franja": "00-03", "comuna": "La Candelaria"},
    {"clase_incidente": "Atropello", "franja": "12-15", "comuna": "La Candelaria"},
    {"clase_incidente": "Choque",    "franja": "00-03", "comuna": "La Candelaria"},
    {"clase_incidente": "Choque",    "franja": "12-15", "comuna": "La Candelaria"},
    {"clase_incidente": "Choque",    "franja": "12-15", "comuna": "El Poblado"},
    {"clase_incidente": "Atropello", "franja": "20-23", "comuna": "Corregimiento de San Antonio de Prado"},
])
ejemplos["prob_muertos_%"] = (100 * mFinal.predict_proba(ejemplos)[:, 1]).round(2)
print("\nProbabilidad estimada para algunos escenarios:")
print(ejemplos.to_string(index=False))

# Coeficientes como razones de momios (odds ratios): >1 sube el riesgo, <1 lo baja
import numpy as np
nombres = mFinal.named_steps["onehot"].get_feature_names_out()
coef = mFinal.named_steps["logit"].coef_[0]
tabla = pd.DataFrame({"variable": [n.replace("cat__", "") for n in nombres],
                      "odds_ratio": np.exp(coef)}).sort_values("odds_ratio", ascending=False)
print("\nRazones de momios (relativas al promedio, por la codificación one-hot):")
print(tabla.round(2).to_string(index=False))
