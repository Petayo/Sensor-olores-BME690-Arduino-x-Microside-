import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np

print("1. Cargando archivos de datos (Aire Limpio vs Café)...")
df_aire = pd.read_csv('aire_limpio.csv')
df_cafe = pd.read_csv('cafe.csv')

# Unir ambas tablas
df = pd.concat([df_aire, df_cafe], ignore_index=True)

# Convertir etiquetas (0 = Aire Limpio, 1 = Café)
mapeo = {'aire_limpio': 0, 'cafe': 1}
df['target'] = df['label'].map(mapeo)

X = df[['gas', 'temp', 'hum', 'press']].values.astype(np.float32)
y = df['target'].values.astype(np.int64)

# Normalización de los datos
X_norm = (X - X.mean(axis=0)) / (X.std(axis=0) + 1e-8)

X_tensor = torch.tensor(X_norm)
y_tensor = torch.tensor(y)

# Red Neuronal PyTorch para 2 clases
class RedOlores(nn.Module):
    def __init__(self):
        super(RedOlores, self).__init__()
        self.capas = nn.Sequential(
            nn.Linear(4, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU(),
            nn.Linear(8, 2)  # 2 clases de salida (Aire vs Café)
        )
        
    def forward(self, x):
        return self.capas(x)

modelo = RedOlores()
criterio = nn.CrossEntropyLoss()
optimizador = optim.Adam(modelo.parameters(), lr=0.01)

print("2. Entrenando la red neuronal en PyTorch...")
for epoch in range(100):
    optimizador.zero_grad()
    salidas = modelo(X_tensor)
    loss = criterio(salidas, y_tensor)
    loss.backward()
    optimizador.step()
    
    if (epoch + 1) % 20 == 0:
        print(f"   Época [{epoch + 1}/100] - Pérdida (Loss): {loss.item():.4f}")

print("✅ ¡Entrenamiento completado!")

print("3. Exportando a formato ONNX...")
modelo.eval()
entrada_ficticia = torch.randn(1, 4, dtype=torch.float32)

nombre_onnx = "clasificador_olores_bme690.onnx"

torch.onnx.export(
    modelo,
    entrada_ficticia,
    nombre_onnx,
    export_params=True,
    opset_version=13,
    input_names=['datos_sensor'],
    output_names=['probabilidades'],
    dynamic_axes={'datos_sensor': {0: 'batch_size'}, 'probabilidades': {0: 'batch_size'}}
)

print(f"\n🎉 ¡LISTO! Tu archivo ONNX (Aire vs Café) ha sido generado: '{nombre_onnx}'")