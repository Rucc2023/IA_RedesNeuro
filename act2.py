# Importar las librerías a utilizar tensorflow para IA y numpy para trabajar arreglos numéricos
import tensorflow as tf
import numpy as np

# Declaramos arreglos de números para entradas y resultados que serán los
# ejemplos que utilizará la red para aprender
centigrados = np.array([-40, -10, 0, 8, 15, 22, 38], dtype=float)
fahrenheit = np.array([-40, 14, 32, 46, 59, 72, 100], dtype=float)

# Diseñar modelo de red neuronal, con el framework Keras definir entradas y salidas.
# Se define el modelo que las conecta, para redes sencillas, el secuencial.
# Se definen las dos capas ocultas (oculta1 y oculta2) de 3 neuronas cada una
oculta1 = tf.keras.layers.Dense(units=3, input_shape=[1])
oculta2 = tf.keras.layers.Dense(units=3)
# Se define la capa de salida (salida) de 1 neurona
salida = tf.keras.layers.Dense(units=1)
# Se crea el modelo secuencial
modelo = tf.keras.Sequential([oculta1, oculta2, salida])

# Se prepara el modelo para el entrenamiento de la red, se define el optimizador y el
# de pérdida, taza de aprendizaje (0.1)
modelo.compile(
    optimizer=tf.keras.optimizers.Adam(0.1),
    loss='mean_squared_error'
)

# Inicia el entrenamiento, se utiliza la función fit, se definen entradas, resultados y el
# número de vueltas o épocas, verbose para que no genere basura
print("Comenzando entrenamiento.....")
historial = modelo.fit(centigrados, fahrenheit, epochs=1000, verbose=False)
print("Modelo entrenado")

# Vemos el resultado de la función de pérdida
import matplotlib.pyplot as plt
plt.xlabel("# Epoca")
plt.ylabel("Magnitud de pérdida")
plt.plot(historial.history["loss"])
# plt.show() # Descomenta para ver la gráfica fuera de Colab

# Realizar la predicción
print("Hagamos una predicción!!!!")
# CORRECCIÓN: Convertimos el valor de entrada [50.00] a un array de NumPy
resultado = modelo.predict(np.array([50.00]))
print("EL resultado es" + str(resultado) + "fahrenheit!")

# Vemos la estructura interna de la red, los datos asignados después del
# entrenamiento
print("Variables internas del modelo")
print(oculta1.get_weights())
print(oculta2.get_weights())
print(salida.get_weights())