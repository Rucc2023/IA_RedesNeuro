# Importar las librerías a utilizar tensorflow para IA y numpy para trabajar arreglos numéricos
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

# Declaramos arreglos de números para entradas y resultados que serán los
# ejemplos que utilizará la red para aprender
centigrados = np.array([-40, -10, 0, 8, 15, 22, 38], dtype=float)
fahrenheit = np.array([-40, 14, 32, 46, 59, 72, 100], dtype=float)

# Diseñar modelo de red neuronal, con el framework Keras definir entradas y salidas.
# Se define el modelo que las conecta, para redes sencillas, el secuencial.
capa = tf.keras.layers.Dense(units=1, input_shape=[1])
modelo = tf.keras.Sequential([capa])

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
print(capa.get_weights())