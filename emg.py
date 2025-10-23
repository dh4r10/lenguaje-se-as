import serial
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from collections import deque
from scipy.signal import butter, filtfilt
import numpy as np

# -----------------------
# CONFIGURACIÓN SERIAL
# -----------------------
PORT = 'COM6'
BAUD = 921600
try:
    ser = serial.Serial(PORT, BAUD, timeout=1)
    print(f"📈 Conectado al puerto {PORT}")
except Exception as e:
    print(f"❌ No se pudo abrir el puerto {PORT}. Error: {e}")
    exit()

# -----------------------
# PIPELINE DE PROCESAMIENTO EMG
# -----------------------
def butter_bandpass(lowcut, highcut, fs, order=4):
    """
    Diseño de filtro Butterworth paso banda.
    Según De Luca et al. (2010): 20-450 Hz elimina artefactos
    de movimiento y ruido de alta frecuencia.
    """
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return b, a

def paso1_filtrar(data, fs=1000, lowcut=20, highcut=450):
    """
    PASO 1: Filtrado Butterworth (20-450 Hz)
    Elimina artefactos de movimiento (<20 Hz) y ruido de alta frecuencia (>450 Hz)
    """
    if len(data) < 15:
        return np.array(data)
    try:
        b, a = butter_bandpass(lowcut, highcut, fs, order=4)
        y = filtfilt(b, a, np.array(data))
        return y
    except:
        return np.array(data)

def paso2_rectificar(data):
    """
    PASO 2: Rectificación de onda completa
    Ecuación (2): x_rect[n] = |x[n]|
    Transforma todos los valores negativos en positivos (Reaz et al., 2006)
    """
    return np.abs(data)

def paso3_suavizar_rms(data, ventana_rms=50):
    """
    PASO 3: Suavizado mediante RMS (Root Mean Square)
    Ecuación (3): RMS = sqrt(1/N * Σ(x[i]²))
    Calcula la envolvente de activación muscular (Clancy et al., 2002)
    """
    if len(data) < ventana_rms:
        return np.zeros(len(data))
    
    rms_signal = np.zeros(len(data))
    for i in range(len(data)):
        if i < ventana_rms:
            ventana = data[:i+1]
        else:
            ventana = data[i-ventana_rms+1:i+1]
        rms_signal[i] = np.sqrt(np.mean(ventana**2))
    
    return rms_signal

# -----------------------
# CONFIGURACIÓN DE VISUALIZACIÓN
# -----------------------
VENTANA = 500  # muestras visibles
FS = 1000      # frecuencia de muestreo (Hz)
VENTANA_RMS = 50  # ventana para cálculo RMS (50 ms a 1000 Hz)

data_raw = deque([0]*VENTANA, maxlen=VENTANA)
data_filtrada = deque([0]*VENTANA, maxlen=VENTANA)
data_rectificada = deque([0]*VENTANA, maxlen=VENTANA)
data_suavizada = deque([0]*VENTANA, maxlen=VENTANA)

# Crear figura con 4 subplots verticales
fig = plt.figure(figsize=(14, 10))
gs = fig.add_gridspec(4, 1, height_ratios=[1, 1, 1, 1], hspace=0.35)

ax1 = fig.add_subplot(gs[0])
ax2 = fig.add_subplot(gs[1])
ax3 = fig.add_subplot(gs[2])
ax4 = fig.add_subplot(gs[3])

# SUBPLOT 1: Señal RAW (sin procesar)
line_raw, = ax1.plot(data_raw, color='#FF6B35', linewidth=1.2)
ax1.set_ylim(0, 4095)
ax1.set_title("1️⃣  Señal EMG sin procesar (RAW)", fontweight='bold', fontsize=11)
ax1.set_ylabel("Amplitud (ADC)")
ax1.grid(True, alpha=0.3)
ax1.text(0.02, 0.95, 'Sin procesamiento', transform=ax1.transAxes, 
         fontsize=9, verticalalignment='top', bbox=dict(boxstyle='round', 
         facecolor='wheat', alpha=0.5))

# SUBPLOT 2: Señal Filtrada (Butterworth 20-450 Hz)
line_filtrada, = ax2.plot(data_filtrada, color='#004E89', linewidth=1.2)
ax2.set_ylim(-2000, 2000)
ax2.set_title("2️⃣  Señal Filtrada (Butterworth 20-450 Hz)", fontweight='bold', fontsize=11)
ax2.set_ylabel("Amplitud")
ax2.axhline(y=0, color='gray', linestyle='--', alpha=0.5, linewidth=0.8)
ax2.grid(True, alpha=0.3)
ax2.text(0.02, 0.95, 'De Luca et al. (2010)', transform=ax2.transAxes, 
         fontsize=9, verticalalignment='top', bbox=dict(boxstyle='round', 
         facecolor='lightblue', alpha=0.5))

# SUBPLOT 3: Señal Rectificada (|x|)
line_rectificada, = ax3.plot(data_rectificada, color='#9D4EDD', linewidth=1.2)
ax3.set_ylim(0, 2000)
ax3.set_title("3️⃣  Señal Rectificada (Onda completa)", fontweight='bold', fontsize=11)
ax3.set_ylabel("Amplitud (|x|)")
ax3.grid(True, alpha=0.3)
ax3.text(0.02, 0.95, 'Ecuación (2): x_rect[n] = |x[n]| (Reaz et al., 2006)', 
         transform=ax3.transAxes, fontsize=9, verticalalignment='top', 
         bbox=dict(boxstyle='round', facecolor='plum', alpha=0.5))

# SUBPLOT 4: Señal Suavizada (RMS)
line_suavizada, = ax4.plot(data_suavizada, color='#00A896', linewidth=2)
ax4.set_ylim(0, 800)
ax4.set_title("4️⃣  Señal Suavizada (RMS - Envolvente)", fontweight='bold', fontsize=11)
ax4.set_xlabel(f"Muestras (últimas {VENTANA} = {VENTANA/FS:.1f} segundos)")
ax4.set_ylabel("RMS")
ax4.grid(True, alpha=0.3)
ax4.text(0.02, 0.95, f'Ecuación (3): Ventana = {VENTANA_RMS} ms (Clancy et al., 2002)', 
         transform=ax4.transAxes, fontsize=9, verticalalignment='top', 
         bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.5))

plt.tight_layout()
plt.ion()
plt.show()

# -----------------------
# ESTADÍSTICAS EN TIEMPO REAL
# -----------------------
contador = 0
print("\n🚀 Iniciando pipeline de procesamiento EMG...")
print("=" * 60)
print("📋 Pipeline: RAW → Filtrado → Rectificado → Suavizado (RMS)")
print("=" * 60)

# -----------------------
# BUCLE PRINCIPAL
# -----------------------
try:
    while True:
        if ser.in_waiting > 0:
            line = ser.readline().decode('utf-8', errors='ignore').strip()
            
            if line.isdigit():
                valor = int(line)
                data_raw.append(valor)
                contador += 1

                # PASO 1: FILTRADO (Butterworth 20-450 Hz)
                filtrada = paso1_filtrar(list(data_raw), fs=FS)
                data_filtrada.clear()
                data_filtrada.extend(filtrada[-VENTANA:])

                # PASO 2: RECTIFICACIÓN (|x|)
                rectificada = paso2_rectificar(filtrada)
                data_rectificada.clear()
                data_rectificada.extend(rectificada[-VENTANA:])

                # PASO 3: SUAVIZADO (RMS)
                suavizada = paso3_suavizar_rms(rectificada, ventana_rms=VENTANA_RMS)
                data_suavizada.clear()
                data_suavizada.extend(suavizada[-VENTANA:])

                # Actualizar todas las gráficas
                line_raw.set_ydata(data_raw)
                line_filtrada.set_ydata(data_filtrada)
                line_rectificada.set_ydata(data_rectificada)
                line_suavizada.set_ydata(data_suavizada)

                # Mostrar estadísticas cada 200 muestras
                if contador % 200 == 0:
                    rms_actual = suavizada[-1] if len(suavizada) > 0 else 0
                    print(f"📊 Muestras: {contador:5d} | "
                          f"RAW: {valor:4d} | "
                          f"Filtrada: {filtrada[-1]:7.1f} | "
                          f"Rectificada: {rectificada[-1]:7.1f} | "
                          f"RMS: {rms_actual:6.1f}")

                plt.pause(0.001)

except KeyboardInterrupt:
    print("\n\n🛑 Lectura detenida por el usuario.")
    print(f"📊 Total de muestras procesadas: {contador}")
    print("\n📚 Referencias bibliográficas:")
    print("  • De Luca et al. (2010) - Filtrado 20-450 Hz")
    print("  • Reaz et al. (2006) - Rectificación de onda completa")
    print("  • Clancy et al. (2002) - Suavizado mediante RMS")
    
except Exception as e:
    print(f"\n❌ Error durante la lectura: {e}")
    
finally:
    ser.close()
    print("🔌 Puerto serial cerrado.")
    plt.ioff()
    plt.show()  # Mantener gráfica visible al cerrar