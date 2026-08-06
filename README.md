👃 Real-Time Odor Classifier (BME690 + PyTorch + ONNX)

This project implements a real-time odor recognition and classification system using the high-precision Bosch BME690 multi-gas sensor connected to an Arduino board. The captured data is processed and classified using a neural network model developed in PyTorch and exported to ONNX Runtime for lightweight and fast inference.

System Architecture
1. Data Acquisition (Hardware)
Sensor: Bosch BME690 (measures gas resistance in Ohms, temperature, humidity, and atmospheric pressure).
Microcontroller: Arduino Uno Q.
Communication Protocol: Serial communication at 115,200 baud.

2. Processing and Training (PyTorch)
Inputs (4 variables): gas, temp, hum, press.
Preprocessing: StandardScaler normalization.
Neural Network: 3-layer Multilayer Perceptron (MLP).
Classes:
0 = Clean Air
1 = Coffee

3. Real-Time Inference (ONNX)
Export of the trained model to ONNX format.
Optimized real-time execution using ONNX Runtime.
Repository Structure
grabar_datos.py: Captures serial port readings and generates CSV files.
entrenar_y_exportar.py: Trains the PyTorch neural network and exports the ONNX model.
probar_onnx_en_vivo.py: Performs real-time inference connected to the Arduino using ONNX Runtime.
clasificador_olores_bme690.onnx: Optimized model for deployment.
aire_limpio.csv: Sample dataset containing clean air measurements.
cafe.csv: Sample dataset containing coffee aroma measurements.

Usage Guide

1. Requirements:
   pip install torch pandas numpy pyserial onnxruntime

2. Data collection:
   python3 grabar_datos.py

3. Training and ONNX export:
   python3 entrenar_y_exportar.py

4. Real-time testing:
   python3 probar_onnx_en_vivo.py
