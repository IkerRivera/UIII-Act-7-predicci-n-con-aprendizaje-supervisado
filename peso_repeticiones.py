
# =====================================================
# EJEMPLO 1: PREDICCION DE PESO LEVANTADO
# A PARTIR DE REPETICIONES ENTRENADAS
# Aprendizaje Supervisado - Regresion Lineal
# Iker Montoya NC 0105
# =====================================================

# 1. IMPORTAR LIBRERIAS
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# 2. CREAR LOS DATOS (20 personas)
np.random.seed(42)

repeticiones = np.random.randint(5, 31, 20)

pesos = 10 + 2.5 * repeticiones + np.random.normal(0, 5, 20)

# Crear tabla (DataFrame)
datos = pd.DataFrame({
    'Repeticiones_entrenadas': repeticiones,
    'Peso_levantado_kg': pesos
})

print("Iker Montoya NC 0105")
print("\nPrimeros 5 datos:")
print(datos.head())

# 3. SEPARAR EN ENTRENAMIENTO Y PRUEBA
X = datos[['Repeticiones_entrenadas']]
y = datos['Peso_levantado_kg']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. ENTRENAR EL MODELO
modelo = LinearRegression()
modelo.fit(X_train, y_train)

# 5. HACER PREDICCIONES
predicciones = modelo.predict(X_test)

# 6. EVALUAR EL MODELO
mse = mean_squared_error(y_test, predicciones)
r2 = r2_score(y_test, predicciones)

print(f"\nError cuadratico medio (MSE): {mse:.2f}")
print(f"R2: {r2:.3f}")

print(f"Formula aprendida:")
print(f"Peso = {modelo.intercept_:.2f} + {modelo.coef_[0]:.2f} * Repeticiones")

# 7. PREDECIR UN CASO NUEVO
nuevas_repeticiones = pd.DataFrame({
    'Repeticiones_entrenadas': [15]
})

peso_predicho = modelo.predict(nuevas_repeticiones)

print("\nPrediccion para 15 repeticiones:")
print(f"Peso predicho: {peso_predicho[0]:.2f} kg")

# 8. VISUALIZAR RESULTADOS
plt.figure(figsize=(10, 6))
sns.set_theme(style="whitegrid")

# Puntos de entrenamiento
sns.scatterplot(
    x=X_train['Repeticiones_entrenadas'],
    y=y_train,
    color='blue',
    s=80,
    label='Entrenamiento'
)

# Puntos de prueba
sns.scatterplot(
    x=X_test['Repeticiones_entrenadas'],
    y=y_test,
    color='red',
    s=80,
    marker='X',
    label='Prueba'
)

# Linea de regresion
x_linea = pd.DataFrame({
    'Repeticiones_entrenadas': np.linspace(5, 30, 100)
})

y_linea = modelo.predict(x_linea)

plt.plot(
    x_linea['Repeticiones_entrenadas'],
    y_linea,
    color='green',
    linewidth=2,
    label='Linea del modelo'
)

# Nueva prediccion
plt.scatter(
    15,
    peso_predicho[0],
    color='orange',
    s=150,
    marker='*',
    label='Nueva prediccion'
)

plt.title('Prediccion de Peso Levantado NC 0105')
plt.xlabel('Repeticiones entrenadas')
plt.ylabel('Peso levantado (kg)')
plt.legend()
plt.tight_layout()
plt.show()

print("\nIker Montoya NC 0105")
