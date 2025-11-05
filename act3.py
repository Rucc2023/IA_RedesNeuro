# Importar las librerías a utilizar tensorflow para IA y numpy para trabajar arreglos numéricos
import tensorflow as tf
import numpy as np

# Declaramos un nuevo conjunto de datos más grande (20 ejemplos) y no lineal (y = x^2 + 5)
# Entradas (x): Números del 1 al 20
centigrados = np.arange(1, 21, dtype=float) 
# Resultados esperados (y): Su cuadrado + 5 (ejemplo: 20^2 + 5 = 405)
fahrenheit = (centigrados**2) + 5 

# Diseñar modelo de red neuronal, con el framework Keras definir entradas y salidas.
# Se define el modelo que las conecta, para redes sencillas, el secuencial.
modelo = tf.keras.Sequential()

# === [CAPA DE ENTRADA] ===
# La primera capa define la forma de entrada y ya es considerada una capa OCULTA
# Usamos 32 neuronas y activación 'relu'
modelo.add(tf.keras.layers.Dense(units=32, input_shape=[1], activation='relu'))

# === [70 CAPAS OCULTAS INTERMEDIAS] ===
# Generamos 70 capas ocultas adicionales con 32 neuronas cada una
for i in range(70):
    modelo.add(tf.keras.layers.Dense(units=32, activation='relu', name=f'oculta_{i+1}'))

# === [CAPA DE SALIDA] ===
# La capa de salida es simple, 1 neurona, sin activación específica (lineal por defecto)
salida = tf.keras.layers.Dense(units=1, name='salida')
modelo.add(salida)

# Se prepara el modelo para el entrenamiento de la red, se define el optimizador y el
# de pérdida, taza de aprendizaje (0.001, ajustada por la profundidad de la red)
modelo.compile(
    optimizer=tf.keras.optimizers.Adam(0.001), # Se baja la taza de aprendizaje por la complejidad
    loss='mean_squared_error'
)

# Inicia el entrenamiento, se utiliza la función fit, se definen entradas, resultados y el
# número de vueltas o épocas. Puede tardar más debido a la profundidad.
print(f"Comenzando entrenamiento de un modelo con {len(modelo.layers)} capas...")
historial = modelo.fit(centigrados, fahrenheit, epochs=2000, verbose=False)
print("Modelo entrenado")

# Vemos el resultado de la función de pérdida
import matplotlib.pyplot as plt
plt.xlabel("# Epoca")
plt.ylabel("Magnitud de pérdida")
plt.plot(historial.history["loss"])
# plt.show() # Descomenta para ver la gráfica fuera de Colab

# Realizar la predicción
print("Hagamos una predicción!!!! (Prediciendo el valor para 21.0)")
# CORRECCIÓN: Usamos np.array() para la entrada. El resultado esperado sería 21^2 + 5 = 446
valor_a_predecir = np.array([21.0])
resultado = modelo.predict(valor_a_predecir)
print("EL resultado es" + str(resultado) + "fahrenheit!")

# Vemos la estructura interna de la red (solo la primera, la última oculta y la salida)
print("\nVariables internas del modelo (Solo Capa 1, 70 y Salida)")
print("Capa Oculta 1 (Entrada):")
print(modelo.get_layer(index=0).get_weights())
print("\nCapa Oculta 70:")
print(modelo.get_layer(index=70).get_weights())
print("\nCapa de Salida:")
print(salida.get_weights())