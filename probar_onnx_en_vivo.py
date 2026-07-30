import serial
import time
import numpy as np
import pandas as pd
import onnxruntime as ort

PUERTO = '/dev/cu.usbmodem19216944992'  # Ajusta según el puerto activo de tu Mac
BAUDIOS = 115200
MODELO_ONNX_PATH = "clasificador_olores_bme690.onnx"

CLASES = {0: "🍃 Aire Limpio", 1: "☕ Café"}

print(f"📦 Cargando modelo ONNX desde '{MODELO_ONNX_PATH}'...")
session = ort.InferenceSession(MODELO_ONNX_PATH)
input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name

# Cargar estadísticas para normalizar exactamente igual al entrenamiento
df_aire = pd.read_csv('aire_limpio.csv')
df_cafe = pd.read_csv('cafe.csv')
df = pd.concat([df_aire, df_cafe], ignore_index=True)

X = df[['gas', 'temp', 'hum', 'press']].values.astype(np.float32)
mean = X.mean(axis=0)
std = X.std(axis=0) + 1e-8

def softmax(x):
    e_x = np.exp(x - np.max(x))
    return e_x / e_x.sum(axis=-1, keepdims=True)

print(f"🔌 Conectando al Arduino en {PUERTO}...")
try:
    conexion = serial.Serial(PUERTO, BAUDIOS, timeout=1)
    print("\n🟢 ¡CONECTADO! Realizando predicciones en vivo...\n")
    
    while True:
        linea = conexion.readline().decode('utf-8').strip()
        if linea:
            datos = linea.split(',')
            if len(datos) == 4:
                raw_input = np.array([float(datos[0]), float(datos[1]), float(datos[2]), float(datos[3])], dtype=np.float32)
                
                norm_input = (raw_input - mean) / std
                norm_input = norm_input.reshape(1, 4)
                
                outputs = session.run([output_name], {input_name: norm_input})
                logits = outputs[0][0]
                probs = softmax(logits)
                
                pred_class_idx = np.argmax(probs)
                pred_label = CLASES[pred_class_idx]
                confianza = probs[pred_class_idx] * 100
                
                print(f"Sensor -> Gas: {raw_input[0]:.0f} Ω | Predicción: {pred_label} ({confianza:.1f}% certeza)    ", end="\r")

except KeyboardInterrupt:
    print("\n\n🔴 Prueba en vivo finalizada.")
    conexion.close()
except Exception as e:
    print(f"\n❌ Error de conexión: {e}")