import serial
import csv
import time

PUERTO = '/dev/cu.usbmodem19216944992'  # Revisa que sea tu puerto activo en Mac
BAUDIOS = 115200

def capturar_olor(nombre_clase, duracion_segundos):
    archivo_csv = f"{nombre_clase}.csv"
    print(f"\n🚀 Iniciando captura para: '{nombre_clase}' ({duracion_segundos/60:.1f} minutos)")
    print("Prepara el sensor... Empezamos en 3 segundos.")
    time.sleep(3)
    
    try:
        conexion = serial.Serial(PUERTO, BAUDIOS, timeout=1)
        
        with open(archivo_csv, mode='w', newline='') as file:
            escritor = csv.writer(file)
            escritor.writerow(["gas", "temp", "hum", "press", "label"]) 
            
            inicio = time.time()
            lecturas = 0
            
            while (time.time() - inicio) < duracion_segundos:
                linea = conexion.readline().decode('utf-8').strip()
                if linea:
                    datos = linea.split(',')
                    if len(datos) == 4:
                        escritor.writerow([datos[0], datos[1], datos[2], datos[3], nombre_clase])
                        lecturas += 1
                        tiempo_restante = int(duracion_segundos - (time.time() - inicio))
                        print(f"[{lecturas} muestras] {nombre_clase} | Tiempo restante: {tiempo_restante}s -> Gas: {datos[0]} Ω   ", end="\r")
                        
        conexion.close()
        print(f"\n✅ Guardadas {lecturas} muestras en '{archivo_csv}'\n")
        
    except Exception as e:
        print(f"\n❌ Error al conectar al puerto: {e}")

# --- RUTINA DE GRABACIÓN (SOLO AIRE Y CAFÉ) ---
# 1. Aire limpio por 2 minutos (120 seg)
input("1. Deja el sensor al aire libre y presiona ENTER para empezar...")
capturar_olor("aire_limpio", duracion_segundos=120)

# 2. Café por 30 minutos (1800 seg)
input("2. Acerca el café al sensor y presiona ENTER para empezar...")
capturar_olor("cafe", duracion_segundos=1800)