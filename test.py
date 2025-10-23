import serial
import matplotlib
matplotlib.use('TkAgg')
import matplotlib.pyplot as plt
from collections import deque
import numpy as np
import time

# -----------------------
# CONFIGURACIÓN
# -----------------------
PORT = 'COM6'  # Cambia según tu puerto
BAUD = 115200
VENTANA = 1000  # muestras para análisis

print("=" * 70)
print("🔬 TEST DE DIAGNÓSTICO - MYOWARE 2.0 SENSOR")
print("=" * 70)

# -----------------------
# CONEXIÓN SERIAL
# -----------------------
try:
    ser = serial.Serial(PORT, BAUD, timeout=1)
    time.sleep(2)  # Esperar estabilización
    print(f"✅ Conectado al puerto {PORT} a {BAUD} baudios")
except Exception as e:
    print(f"❌ ERROR: No se pudo conectar al puerto {PORT}")
    print(f"   Detalle: {e}")
    print("\n💡 SOLUCIONES:")
    print("   1. Verifica que el Arduino esté conectado")
    print("   2. Revisa el puerto COM en el Administrador de dispositivos")
    print("   3. Cierra otros programas que usen el puerto serial")
    exit()

# -----------------------
# ALMACENAMIENTO DE DATOS
# -----------------------
datos_test = deque(maxlen=VENTANA)
tiempos = []
inicio_test = time.time()

# -----------------------
# CONFIGURACIÓN DE GRÁFICAS
# -----------------------
fig = plt.figure(figsize=(14, 9))
gs = fig.add_gridspec(3, 2, hspace=0.35, wspace=0.3)

ax_signal = fig.add_subplot(gs[0, :])  # Señal en tiempo real
ax_stats = fig.add_subplot(gs[1, 0])   # Histograma
ax_quality = fig.add_subplot(gs[1, 1])  # Indicadores de calidad
ax_test = fig.add_subplot(gs[2, :])    # Resultados del test

# Señal en tiempo real
line_signal, = ax_signal.plot(datos_test, color='#00A896', linewidth=1.5)
ax_signal.set_ylim(0, 4095)
ax_signal.set_title("📊 Señal MyoWare 2.0 en Tiempo Real", fontweight='bold', fontsize=12)
ax_signal.set_ylabel("Amplitud (ADC)")
ax_signal.set_xlabel("Muestras")
ax_signal.grid(True, alpha=0.3)

# Histograma
ax_stats.set_title("📈 Distribución de Valores", fontweight='bold', fontsize=11)
ax_stats.set_xlabel("Amplitud")
ax_stats.set_ylabel("Frecuencia")
ax_stats.grid(True, alpha=0.3)

# Panel de calidad
ax_quality.axis('off')
ax_quality.set_title("🔍 Indicadores de Calidad", fontweight='bold', fontsize=11)

# Resultados del test
ax_test.axis('off')
ax_test.set_title("✅ Resultados del Test", fontweight='bold', fontsize=11)

plt.ion()
plt.show()

# -----------------------
# FUNCIONES DE DIAGNÓSTICO
# -----------------------
def analizar_calidad_señal(datos):
    """Analiza la calidad de la señal EMG"""
    if len(datos) < 100:
        return None
    
    arr = np.array(datos)
    
    resultados = {
        'media': np.mean(arr),
        'std': np.std(arr),
        'min': np.min(arr),
        'max': np.max(arr),
        'rango': np.max(arr) - np.min(arr),
        'snr': np.mean(arr) / (np.std(arr) + 1e-6),
        'valores_saturados': np.sum((arr <= 10) | (arr >= 4085)),
        'porcentaje_saturacion': 100 * np.sum((arr <= 10) | (arr >= 4085)) / len(arr)
    }
    
    return resultados

def diagnosticar_sensor(resultados):
    """Genera diagnóstico basado en los resultados"""
    if resultados is None:
        return "⏳ Recopilando datos..."
    
    problemas = []
    estado = "✅ SENSOR FUNCIONANDO CORRECTAMENTE"
    
    # Test 1: Saturación
    if resultados['porcentaje_saturacion'] > 5:
        problemas.append("⚠️ Alta saturación de señal (>5%)")
        estado = "⚠️ SENSOR CON PROBLEMAS"
    
    # Test 2: Línea base
    if resultados['media'] < 50 or resultados['media'] > 4000:
        problemas.append("⚠️ Línea base fuera de rango normal")
        estado = "⚠️ SENSOR CON PROBLEMAS"
    
    # Test 3: Variabilidad
    if resultados['std'] < 5:
        problemas.append("⚠️ Señal muy estable (posible desconexión)")
        estado = "❌ SENSOR NO DETECTA SEÑAL"
    elif resultados['std'] > 500:
        problemas.append("⚠️ Ruido excesivo")
        estado = "⚠️ SENSOR CON PROBLEMAS"
    
    # Test 4: Rango dinámico
    if resultados['rango'] < 50:
        problemas.append("⚠️ Rango dinámico muy bajo")
        estado = "❌ SENSOR NO RESPONDE"
    
    # Test 5: SNR
    if resultados['snr'] < 2:
        problemas.append("⚠️ Relación señal/ruido baja")
    
    return estado, problemas

# -----------------------
# BUCLE DE TEST
# -----------------------
print("\n🔬 Iniciando test de diagnóstico...")
print("📋 INSTRUCCIONES:")
print("   1. Deja el músculo relajado por 5 segundos")
print("   2. Realiza 3-4 contracciones fuertes")
print("   3. Observa las gráficas y los resultados")
print("\n⏱️  El test durará aproximadamente 15 segundos...")
print("=" * 70)

contador = 0
tiempo_inicio = time.time()

try:
    while True:
        if ser.in_waiting > 0:
            line = ser.readline().decode('utf-8', errors='ignore').strip()
            
            if line.isdigit():
                valor = int(line)
                datos_test.append(valor)
                contador += 1
                
                tiempo_actual = time.time() - inicio_test
                tiempos.append(tiempo_actual)
                
                # Actualizar gráfica de señal
                line_signal.set_ydata(datos_test)
                line_signal.set_xdata(range(len(datos_test)))
                ax_signal.set_xlim(0, len(datos_test))
                
                # Cada 100 muestras, actualizar análisis
                if contador % 100 == 0 and len(datos_test) >= 100:
                    resultados = analizar_calidad_señal(list(datos_test))
                    estado, problemas = diagnosticar_sensor(resultados)
                    
                    # Actualizar histograma
                    ax_stats.clear()
                    ax_stats.hist(datos_test, bins=30, color='#004E89', alpha=0.7, edgecolor='black')
                    ax_stats.set_title("📈 Distribución de Valores", fontweight='bold', fontsize=11)
                    ax_stats.set_xlabel("Amplitud")
                    ax_stats.set_ylabel("Frecuencia")
                    ax_stats.grid(True, alpha=0.3)
                    
                    # Actualizar panel de calidad
                    ax_quality.clear()
                    ax_quality.axis('off')
                    ax_quality.set_title("🔍 Indicadores de Calidad", fontweight='bold', fontsize=11)
                    
                    info_text = f"""
📊 ESTADÍSTICAS:
   Media: {resultados['media']:.1f}
   Desv. Estándar: {resultados['std']:.1f}
   Rango: {resultados['min']:.0f} - {resultados['max']:.0f}
   SNR: {resultados['snr']:.2f}
   
⚡ SATURACIÓN:
   Valores saturados: {resultados['valores_saturados']}
   Porcentaje: {resultados['porcentaje_saturacion']:.2f}%
   
📈 MUESTRAS: {contador}
⏱️  TIEMPO: {tiempo_actual:.1f}s
                    """
                    ax_quality.text(0.05, 0.95, info_text, transform=ax_quality.transAxes,
                                   fontsize=10, verticalalignment='top', fontfamily='monospace',
                                   bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
                    
                    # Actualizar resultados del test
                    ax_test.clear()
                    ax_test.axis('off')
                    ax_test.set_title("✅ Resultados del Test", fontweight='bold', fontsize=11)
                    
                    resultado_text = f"\n{estado}\n\n"
                    if problemas:
                        resultado_text += "⚠️ PROBLEMAS DETECTADOS:\n"
                        for p in problemas:
                            resultado_text += f"   {p}\n"
                    else:
                        resultado_text += "✅ No se detectaron problemas\n"
                        resultado_text += "\n💡 RECOMENDACIONES:\n"
                        resultado_text += "   • Electrodos bien colocados\n"
                        resultado_text += "   • Señal dentro de rango normal\n"
                        resultado_text += "   • Listo para usar en aplicaciones\n"
                    
                    color = 'lightgreen' if not problemas else 'lightyellow'
                    ax_test.text(0.05, 0.95, resultado_text, transform=ax_test.transAxes,
                                fontsize=11, verticalalignment='top', fontfamily='monospace',
                                bbox=dict(boxstyle='round', facecolor=color, alpha=0.7))
                    
                    # Imprimir en consola
                    print(f"📊 Muestras: {contador:4d} | "
                          f"Actual: {valor:4d} | "
                          f"Media: {resultados['media']:6.1f} | "
                          f"STD: {resultados['std']:6.1f}")
                
                plt.pause(0.001)
                
                # Finalizar test después de 15 segundos
                if tiempo_actual > 15:
                    break

except KeyboardInterrupt:
    print("\n\n🛑 Test interrumpido por el usuario.")

except Exception as e:
    print(f"\n❌ Error durante el test: {e}")

finally:
    ser.close()
    
    # RESUMEN FINAL
    if len(datos_test) >= 100:
        resultados_final = analizar_calidad_señal(list(datos_test))
        estado_final, problemas_final = diagnosticar_sensor(resultados_final)
        
        print("\n" + "=" * 70)
        print("📋 RESUMEN DEL TEST MYOWARE 2.0")
        print("=" * 70)
        print(f"\n{estado_final}\n")
        print(f"📊 Muestras analizadas: {contador}")
        print(f"⏱️  Duración del test: {tiempo_actual:.1f} segundos")
        print(f"\n📈 ESTADÍSTICAS FINALES:")
        print(f"   Media: {resultados_final['media']:.2f}")
        print(f"   Desviación estándar: {resultados_final['std']:.2f}")
        print(f"   Rango: [{resultados_final['min']:.0f}, {resultados_final['max']:.0f}]")
        print(f"   SNR: {resultados_final['snr']:.2f}")
        print(f"   Saturación: {resultados_final['porcentaje_saturacion']:.2f}%")
        
        if problemas_final:
            print(f"\n⚠️ PROBLEMAS DETECTADOS:")
            for p in problemas_final:
                print(f"   {p}")
            print(f"\n💡 SOLUCIONES SUGERIDAS:")
            print(f"   • Verifica la colocación de los electrodos")
            print(f"   • Limpia la piel con alcohol")
            print(f"   • Asegura buena conexión entre sensor y Arduino")
            print(f"   • Revisa la alimentación del sensor (3.3V o 5V)")
        else:
            print(f"\n✅ El sensor funciona correctamente")
            print(f"   Listo para usar en tu aplicación")
        
        print("\n" + "=" * 70)
    
    print("🔌 Puerto serial cerrado.")
    print("📊 Gráficas permanecerán abiertas. Cierra la ventana para salir.")
    plt.ioff()
    plt.show()