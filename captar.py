import serial
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from collections import deque
from scipy.signal import butter, filtfilt
import numpy as np
import time
import os
from datetime import datetime

# -----------------------
# CONFIGURACIÓN
# -----------------------
PORT = 'COM6'
BAUD = 921600
FS = 1000  # Frecuencia de muestreo

# Configuración de captura
DURACION_SEÑAL = 2.0  # segundos por señal
MUESTRAS_POR_SEÑAL = int(DURACION_SEÑAL * FS)
NUM_CLASES = 3  # Número de gestos/movimientos diferentes
MUESTRAS_POR_CLASE = 20  # Cuántas veces repetir cada gesto

# Crear carpeta para guardar datos
CARPETA_DATOS = "datos_emg_cnn"
if not os.path.exists(CARPETA_DATOS):
    os.makedirs(CARPETA_DATOS)
    print(f"📁 Carpeta '{CARPETA_DATOS}' creada")

# -----------------------
# PROCESAMIENTO EMG
# -----------------------
def butter_bandpass(lowcut, highcut, fs, order=4):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return b, a

def procesar_señal(data, fs=1000, longitud_fija=None):
    """Aplica el pipeline completo: Filtrado + Rectificación + Normalización"""
    data = np.array(data)
    
    # Verificar longitud mínima (padlen del filtro es ~27 para orden 4)
    if len(data) < 100:
        print(f"   ⚠️ Señal muy corta ({len(data)} muestras), omitiendo filtrado")
        # Solo rectificar y normalizar sin filtrar
        rectificada = np.abs(data)
        normalizada = (rectificada - np.min(rectificada)) / (np.max(rectificada) - np.min(rectificada) + 1e-8)
    else:
        try:
            # 1. Filtrado Butterworth (20-450 Hz)
            b, a = butter_bandpass(20, 450, fs, order=4)
            filtrada = filtfilt(b, a, data)
            
            # 2. Rectificación
            rectificada = np.abs(filtrada)
            
            # 3. Normalización (0-1)
            normalizada = (rectificada - np.min(rectificada)) / (np.max(rectificada) - np.min(rectificada) + 1e-8)
        
        except Exception as e:
            print(f"   ⚠️ Error en filtrado: {e}. Procesando sin filtrar...")
            # Fallback: solo rectificar y normalizar
            rectificada = np.abs(data)
            normalizada = (rectificada - np.min(rectificada)) / (np.max(rectificada) - np.min(rectificada) + 1e-8)
    
    # Ajustar a longitud fija si se especifica
    if longitud_fija is not None:
        if len(normalizada) > longitud_fija:
            # Truncar
            normalizada = normalizada[:longitud_fija]
        elif len(normalizada) < longitud_fija:
            # Rellenar con zeros (padding)
            padding = np.zeros(longitud_fija - len(normalizada))
            normalizada = np.concatenate([normalizada, padding])
    
    return normalizada

# -----------------------
# CONEXIÓN SERIAL
# -----------------------
try:
    ser = serial.Serial(PORT, BAUD, timeout=1)
    time.sleep(2)
    print(f"✅ Conectado al puerto {PORT}")
except Exception as e:
    print(f"❌ Error al conectar: {e}")
    exit()

# -----------------------
# INTERFAZ DE CAPTURA
# -----------------------
fig = plt.figure(figsize=(14, 8))
gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)

ax_signal = fig.add_subplot(gs[0, :])
ax_progress = fig.add_subplot(gs[1, 0])
ax_info = fig.add_subplot(gs[1, 1])

# Configurar gráfica de señal
buffer_visual = deque([0]*500, maxlen=500)
line_signal, = ax_signal.plot(buffer_visual, color='#00A896', linewidth=1.5)
ax_signal.set_ylim(0, 4095)
ax_signal.set_title("📊 Señal EMG en Tiempo Real", fontweight='bold', fontsize=12)
ax_signal.set_ylabel("Amplitud")
ax_signal.grid(True, alpha=0.3)

# Progreso
ax_progress.set_xlim(0, NUM_CLASES)
ax_progress.set_ylim(0, MUESTRAS_POR_CLASE)
ax_progress.set_xlabel("Clase (Gesto)")
ax_progress.set_ylabel("Muestras capturadas")
ax_progress.set_title("📈 Progreso de Captura", fontweight='bold')
ax_progress.grid(True, alpha=0.3)

# Panel de información
ax_info.axis('off')

plt.ion()
plt.show()

# -----------------------
# DICCIONARIO DE CLASES
# -----------------------
print("\n" + "=" * 70)
print("🎯 RECOLECTOR DE DATOS EMG PARA CNN")
print("=" * 70)
print(f"\n📋 Configuración:")
print(f"   • Número de clases (gestos): {NUM_CLASES}")
print(f"   • Muestras por clase: {MUESTRAS_POR_CLASE}")
print(f"   • Duración por señal: {DURACION_SEÑAL} segundos")
print(f"   • Total de señales a capturar: {NUM_CLASES * MUESTRAS_POR_CLASE}")

# Pedir nombres de las clases
clases = {}
print(f"\n🏷️  Define tus {NUM_CLASES} gestos/movimientos:")
for i in range(NUM_CLASES):
    nombre = input(f"   Clase {i}: ").strip()
    if not nombre:
        nombre = f"Gesto_{i}"
    clases[i] = nombre
    print(f"      ✓ Clase {i}: {nombre}")

# -----------------------
# FUNCIÓN DE CAPTURA
# -----------------------
def capturar_señal(duracion=DURACION_SEÑAL):
    """Captura una señal EMG durante 'duracion' segundos"""
    señal = []
    inicio = time.time()
    muestras_esperadas = int(duracion * FS)
    
    while (time.time() - inicio) < duracion:
        if ser.in_waiting > 0:
            line = ser.readline().decode('utf-8', errors='ignore').strip()
            if line.isdigit():
                valor = int(line)
                señal.append(valor)
                buffer_visual.append(valor)
                
                # Actualizar visualización cada 10 muestras (más rápido)
                if len(señal) % 10 == 0:
                    line_signal.set_ydata(buffer_visual)
                    plt.pause(0.001)
    
    print(f"   📊 Capturadas {len(señal)} muestras (esperadas: ~{muestras_esperadas})")
    
    # Si la señal es muy corta, advertir
    if len(señal) < 500:
        print(f"   ⚠️ ADVERTENCIA: Pocas muestras. Verifica velocidad del Arduino (baudrate)")
    
    return np.array(señal)

# -----------------------
# RECOLECCIÓN DE DATOS
# -----------------------
datos_recolectados = {i: [] for i in range(NUM_CLASES)}
longitudes_señales = []  # Para calcular longitud promedio
barras_progreso = None

print("\n" + "=" * 70)
print("🚀 INICIANDO RECOLECCIÓN DE DATOS")
print("=" * 70)

try:
    for clase_id in range(NUM_CLASES):
        nombre_clase = clases[clase_id]
        
        print(f"\n{'='*70}")
        print(f"🎯 CLASE {clase_id}: {nombre_clase.upper()}")
        print(f"{'='*70}")
        print(f"📊 Capturarás {MUESTRAS_POR_CLASE} muestras de este gesto")
        
        input(f"\n⏸️  Prepárate para realizar '{nombre_clase}'. Presiona ENTER cuando estés listo...")
        
        for muestra in range(MUESTRAS_POR_CLASE):
            print(f"\n🔴 Muestra {muestra+1}/{MUESTRAS_POR_CLASE}")
            print(f"   ⏱️  Realizando '{nombre_clase}' en 3 segundos...")
            
            # Cuenta regresiva
            for t in range(3, 0, -1):
                print(f"      {t}...", end=' ', flush=True)
                time.sleep(1)
            print("¡AHORA! 💪")
            
            # Capturar señal
            ax_signal.set_title(f"🔴 GRABANDO - Clase: {nombre_clase} ({muestra+1}/{MUESTRAS_POR_CLASE})", 
                              fontweight='bold', fontsize=12, color='red')
            señal_raw = capturar_señal(DURACION_SEÑAL)
            
            # Guardar longitud para calcular promedio
            longitudes_señales.append(len(señal_raw))
            
            # No procesar aún, guardar raw por ahora
            datos_recolectados[clase_id].append(señal_raw)
            
            ax_signal.set_title("✅ Señal capturada - Descansa", fontweight='bold', 
                              fontsize=12, color='green')
            
            # Actualizar progreso
            ax_progress.clear()
            posiciones = []
            alturas = []
            colores = []
            for cid in range(NUM_CLASES):
                posiciones.append(cid)
                alturas.append(len(datos_recolectados[cid]))
                colores.append('#00A896' if cid <= clase_id else '#CCCCCC')
            
            ax_progress.bar(posiciones, alturas, color=colores, edgecolor='black')
            ax_progress.set_xlim(-0.5, NUM_CLASES-0.5)
            ax_progress.set_ylim(0, MUESTRAS_POR_CLASE)
            ax_progress.set_xlabel("Clase (Gesto)")
            ax_progress.set_ylabel("Muestras capturadas")
            ax_progress.set_title("📈 Progreso de Captura", fontweight='bold')
            ax_progress.set_xticks(range(NUM_CLASES))
            ax_progress.set_xticklabels([clases[i] for i in range(NUM_CLASES)], rotation=45, ha='right')
            ax_progress.axhline(y=MUESTRAS_POR_CLASE, color='red', linestyle='--', linewidth=2)
            ax_progress.grid(True, alpha=0.3, axis='y')
            
            # Actualizar info
            ax_info.clear()
            ax_info.axis('off')
            total_capturado = sum(len(datos_recolectados[i]) for i in range(NUM_CLASES))
            total_objetivo = NUM_CLASES * MUESTRAS_POR_CLASE
            porcentaje = (total_capturado / total_objetivo) * 100
            
            info_text = f"""
📊 ESTADÍSTICAS:
   
   Clase actual: {nombre_clase}
   Progreso clase: {len(datos_recolectados[clase_id])}/{MUESTRAS_POR_CLASE}
   
   Total capturado: {total_capturado}/{total_objetivo}
   Progreso total: {porcentaje:.1f}%
   
   Muestras en señal: {len(señal_raw)}
   Duración: {DURACION_SEÑAL}s
            """
            ax_info.text(0.05, 0.95, info_text, transform=ax_info.transAxes,
                        fontsize=11, verticalalignment='top', fontfamily='monospace',
                        bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7))
            
            plt.pause(0.1)
            
            # Tiempo de descanso entre muestras
            if muestra < MUESTRAS_POR_CLASE - 1:
                print(f"   ⏸️  Descansa 3 segundos...")
                time.sleep(3)
        
        print(f"\n✅ Clase '{nombre_clase}' completada!")
    
    # -----------------------
    # GUARDAR DATOS
    # -----------------------
    print("\n" + "=" * 70)
    print("💾 GUARDANDO DATOS")
    print("=" * 70)
    
    # Calcular longitud fija (usar la mínima para no perder datos)
    longitud_fija = min(longitudes_señales)
    print(f"   📏 Longitudes: min={min(longitudes_señales)}, max={max(longitudes_señales)}, promedio={np.mean(longitudes_señales):.0f}")
    print(f"   ✂️  Ajustando todas las señales a {longitud_fija} muestras")
    
    # Procesar todas las señales con longitud fija
    datos_procesados = {i: [] for i in range(NUM_CLASES)}
    for clase_id, señales_raw in datos_recolectados.items():
        print(f"   🔄 Procesando clase {clase_id} ({clases[clase_id]})...")
        for señal_raw in señales_raw:
            señal_procesada = procesar_señal(señal_raw, fs=FS, longitud_fija=longitud_fija)
            datos_procesados[clase_id].append(señal_procesada)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Guardar en formato .npy (recomendado para CNNs)
    for clase_id, señales in datos_procesados.items():
        nombre_clase = clases[clase_id]
        arr = np.array(señales)  # Shape: (MUESTRAS_POR_CLASE, longitud_fija)
        
        archivo = os.path.join(CARPETA_DATOS, f"clase_{clase_id}_{nombre_clase}_{timestamp}.npy")
        np.save(archivo, arr)
        print(f"   ✓ Guardado: {archivo}")
        print(f"     Shape: {arr.shape}")
    
    # Guardar también metadatos
    metadata = {
        'clases': clases,
        'duracion_señal': DURACION_SEÑAL,
        'frecuencia_muestreo': FS,
        'muestras_por_clase': MUESTRAS_POR_CLASE,
        'longitud_fija': longitud_fija,
        'fecha': timestamp,
        'procesamiento': 'Butterworth 20-450Hz + Rectificación + Normalización + Padding/Truncado'
    }
    
    archivo_meta = os.path.join(CARPETA_DATOS, f"metadata_{timestamp}.npy")
    np.save(archivo_meta, metadata)
    print(f"   ✓ Metadatos guardados: {archivo_meta}")
    
    # Guardar todo junto en un archivo consolidado
    datos_consolidados = {
        'X': [],  # Señales
        'y': [],  # Etiquetas
        'clases': clases,
        'metadata': metadata
    }
    
    for clase_id, señales in datos_procesados.items():
        for señal in señales:
            datos_consolidados['X'].append(señal)
            datos_consolidados['y'].append(clase_id)
    
    datos_consolidados['X'] = np.array(datos_consolidados['X'])
    datos_consolidados['y'] = np.array(datos_consolidados['y'])
    
    archivo_consolidado = os.path.join(CARPETA_DATOS, f"dataset_completo_{timestamp}.npy")
    np.save(archivo_consolidado, datos_consolidados)
    print(f"   ✓ Dataset completo: {archivo_consolidado}")
    print(f"     X shape: {datos_consolidados['X'].shape}")
    print(f"     y shape: {datos_consolidados['y'].shape}")
    
    # -----------------------
    # CÓDIGO PARA CARGAR DATOS
    # -----------------------
    print("\n" + "=" * 70)
    print("📝 CÓDIGO PARA CARGAR LOS DATOS EN TU CNN")
    print("=" * 70)
    print(f"""
# Cargar dataset completo
import numpy as np

datos = np.load('{archivo_consolidado}', allow_pickle=True).item()
X = datos['X']  # Shape: ({datos_consolidados['X'].shape})
y = datos['y']  # Shape: ({datos_consolidados['y'].shape})
clases = datos['clases']

# Para CNNs, probablemente necesites reshape:
# Si es 1D-CNN: X = X.reshape(X.shape[0], X.shape[1], 1)
# Si es 2D-CNN con espectrograma: procesar con STFT o similar

print(f"Señales: {{X.shape}}")
print(f"Etiquetas: {{y.shape}}")
print(f"Clases: {{clases}}")
    """)
    
    print("\n✅ ¡RECOLECCIÓN COMPLETADA EXITOSAMENTE!")
    print(f"📁 Datos guardados en: {CARPETA_DATOS}")
    
except KeyboardInterrupt:
    print("\n\n🛑 Recolección interrumpida por el usuario")
    print("⚠️  Guardando datos parciales...")
    
    # Guardar datos parciales
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    for clase_id, señales in datos_recolectados.items():
        if señales:
            nombre_clase = clases[clase_id]
            arr = np.array(señales)
            archivo = os.path.join(CARPETA_DATOS, f"clase_{clase_id}_{nombre_clase}_PARCIAL_{timestamp}.npy")
            np.save(archivo, arr)
            print(f"   ✓ Guardado parcial: {archivo} ({len(señales)} muestras)")

except Exception as e:
    print(f"\n❌ Error: {e}")

finally:
    ser.close()
    print("\n🔌 Puerto serial cerrado")
    plt.ioff()
    plt.show()