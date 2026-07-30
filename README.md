# 👃 Clasificador de Olores en Tiempo Real (BME690 + PyTorch + ONNX)

Este proyecto implementa un sistema de reconocimiento y clasificación de olores en tiempo real utilizando el sensor multigas de alta precisión Bosch BME690 conectado a una placa Arduino. Los datos capturados se procesan y clasifican mediante un modelo de red neuronal desarrollado en PyTorch y exportado a ONNX Runtime para inferencia ligera y rápida.

## 🛠️ Arquitectura del Sistema

1. Captura de Datos (Hardware):
   * Sensor: Bosch BME690 (Medición de resistencia de gas en Ohms, temperatura, humedad y presión atmosférica).
   * Microcontrolador: Arduino Uno Q.
   * Protocolo: Comunicación serie a 115,200 baudios.

2. Procesamiento y Entrenamiento (PyTorch):
   * Entradas (4 variables): gas, temp, hum, press.
   * Preprocesamiento: Normalización StandardScaler.
   * Red Neuronal: Perceptrón multicapa (MLP) de 3 capas.
   * Clases: 0 = Aire Limpio, 1 = Café.

3. Inferencia en Tiempo Real (ONNX):
   * Exportación del modelo entrenado a formato ONNX.
   * Ejecución optimizada en tiempo real mediante ONNX Runtime.

## 📁 Estructura del Repositorio

* grabar_datos.py: Captura lecturas del puerto serie y genera archivos CSV.
* entrenar_y_exportar.py: Entrena la red neuronal en PyTorch y genera el modelo ONNX.
* probar_onnx_en_vivo.py: Inferencia en tiempo real conectada al Arduino mediante ONNX.
* clasificador_olores_bme690.onnx: Modelo optimizado para despliegue.
* aire_limpio.csv: Dataset de muestra para aire limpio.
* cafe.csv: Dataset de muestra con aroma de café.

## 🚀 Guía de Uso

1. Requisitos:
   pip install torch pandas numpy pyserial onnxruntime

2. Captura de Datos:
   python3 grabar_datos.py

3. Entrenamiento y Exportación:
   python3 entrenar_y_exportar.py

4. Prueba en Vivo:
   python3 probar_onnx_en_vivo.py
