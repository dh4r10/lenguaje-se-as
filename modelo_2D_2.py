import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from scipy import signal as sig
import matplotlib.pyplot as plt
import os

# -----------------------
# 1. CARGAR DATOS DE MÚLTIPLES PERSONAS
# -----------------------
print("=" * 70)
print("🧠 MODELO CNN 2D SIMPLIFICADO Y ESTABLE")
print("=" * 70)

# Ruta a tu carpeta de datos
CARPETA_DATOS = "datos_emg_cnn/prueba_1"

# Lista de carpetas de personas
carpetas_personas = ['primera_toma', 'segunda_toma', 'tercera_toma', 'cuarta_toma', 'quinta_toma']

print(f"\n📂 Cargando datos de múltiples personas...")
print(f"   Carpeta base: {CARPETA_DATOS}")

# Verificar que existe la carpeta base
if not os.path.exists(CARPETA_DATOS):
    print(f"❌ ERROR: No existe la carpeta {CARPETA_DATOS}")
    exit()

# Listas para almacenar todos los datos
X_total = []
y_total = []
clases = None
metadata = None

# Cargar datos de cada persona
for i, carpeta_persona in enumerate(carpetas_personas):
    ruta_persona = os.path.join(CARPETA_DATOS, carpeta_persona)
    
    if not os.path.exists(ruta_persona):
        print(f"   ⚠️ No se encontró: {carpeta_persona}")
        continue
    
    # Buscar archivo dataset_completo en esta carpeta
    try:
        archivos = [f for f in os.listdir(ruta_persona) if f.startswith('dataset_completo') and f.endswith('.npy')]
    except Exception as e:
        print(f"   ❌ Error leyendo {carpeta_persona}: {e}")
        continue
    
    if not archivos:
        print(f"   ⚠️ No hay dataset_completo en: {carpeta_persona}")
        continue
    
    archivo_mas_reciente = sorted(archivos)[-1]
    ruta_datos = os.path.join(ruta_persona, archivo_mas_reciente)
    
    # Cargar datos
    try:
        datos = np.load(ruta_datos, allow_pickle=True).item()
        
        X_persona = datos['X']
        y_persona = datos['y']
        
        X_total.append(X_persona)
        y_total.extend(y_persona)
        
        # Guardar clases y metadata (son iguales para todos)
        if clases is None:
            clases = datos['clases']
            metadata = datos['metadata']
        
        print(f"   ✓ {carpeta_persona}: {len(X_persona)} muestras cargadas")
    except Exception as e:
        print(f"   ❌ Error cargando {carpeta_persona}: {e}")
        continue

# Verificar que se cargaron datos
if len(X_total) == 0:
    print("\n❌ ERROR: No se cargaron datos de ninguna carpeta")
    print("   Verifica que las carpetas existan y contengan dataset_completo_*.npy")
    exit()

# Concatenar todos los datos
X = np.concatenate(X_total, axis=0)
y = np.array(y_total)

print(f"\n📊 Información del dataset combinado:")
print(f"   • Forma de X: {X.shape}")
print(f"   • Forma de y: {y.shape}")
print(f"   • Número de clases: {len(clases)}")
print(f"   • Clases: {clases}")
print(f"   • Total de muestras: {len(X)}")

# -----------------------
# 2. CONVERTIR SEÑALES 1D A ESPECTROGRAMAS 2D SIMPLE
# -----------------------
print(f"\n🔄 Convirtiendo señales 1D a espectrogramas 2D...")

def señal_a_espectrograma(señal, fs=1000, nperseg=32):
    """Conversión simple y confiable"""
    f, t, Sxx = sig.spectrogram(señal, fs=fs, nperseg=nperseg, noverlap=nperseg//2)
    
    # Log scale
    Sxx_log = np.log10(Sxx + 1e-10)
    
    return Sxx_log

# Convertir todas las señales
X_espectrogramas = []
fs = metadata.get('frecuencia_muestreo', 1000) if metadata else 1000

print(f"   • Frecuencia de muestreo: {fs} Hz")

for i, señal in enumerate(X):
    espectrograma = señal_a_espectrograma(señal, fs=fs)
    X_espectrogramas.append(espectrograma)

X_espectrogramas = np.array(X_espectrogramas)

print(f"   ✓ Forma espectrogramas: {X_espectrogramas.shape}")

# -----------------------
# 3. NORMALIZACIÓN GLOBAL SIMPLE
# -----------------------
print(f"\n📐 Normalizando datos...")

# Calcular estadísticas globales ANTES de dividir
mean_global = np.mean(X_espectrogramas)
std_global = np.std(X_espectrogramas)

print(f"   • Media global: {mean_global:.4f}")
print(f"   • Std global: {std_global:.4f}")

# -----------------------
# 4. DIVIDIR DATOS CON SHUFFLE
# -----------------------
print(f"\n✂️  Dividiendo datos (90/10)...")

from sklearn.model_selection import train_test_split

# Mezclar bien los datos
indices = np.arange(len(X_espectrogramas))
np.random.seed(42)
np.random.shuffle(indices)

X_espectrogramas = X_espectrogramas[indices]
y = y[indices]

# Dividir train/test (90/10)
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X_espectrogramas, y,
    test_size=0.1,
    stratify=y,
    random_state=42
)

print(f"   • X_train_full: {X_train_full.shape}")
print(f"   • X_test: {X_test.shape}")
print(f"   • Distribución test:", {clases[i]: np.sum(y_test == i) for i in clases.keys()})

# -----------------------
# 5. DATA AUGMENTATION MODERADO (solo x2)
# -----------------------
print(f"\n🔄 Aplicando data augmentation moderado...")

def augmentar_simple(espectrograma):
    """Augmentation suave y conservador"""
    aug = espectrograma.copy()
    
    # Solo ruido pequeño y escalado ligero
    if np.random.rand() > 0.5:
        ruido = np.random.normal(0, 0.03 * np.std(aug), aug.shape)
        aug = aug + ruido
    
    if np.random.rand() > 0.5:
        factor = np.random.uniform(0.95, 1.05)
        aug = aug * factor
    
    return aug

# Generar solo 1 versión aumentada por muestra
X_train_aug = []
y_train_aug = []

for i in range(len(X_train_full)):
    # Original
    X_train_aug.append(X_train_full[i])
    y_train_aug.append(y_train_full[i])
    
    # 1 versión aumentada
    aug = augmentar_simple(X_train_full[i])
    X_train_aug.append(aug)
    y_train_aug.append(y_train_full[i])

X_train = np.array(X_train_aug)
y_train = np.array(y_train_aug)

print(f"   ✓ Dataset aumentado x2: {X_train.shape}")
print(f"   • Distribución:", {clases[i]: np.sum(y_train == i) for i in clases.keys()})

# -----------------------
# 6. PREPARAR DATOS PARA CNN 2D
# -----------------------
print(f"\n🔄 Preparando datos para CNN 2D...")

# Reshape
X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], X_train.shape[2], 1)
X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], X_test.shape[2], 1)

# Normalizar con estadísticas globales
X_train = (X_train - mean_global) / (std_global + 1e-8)
X_test = (X_test - mean_global) / (std_global + 1e-8)

print(f"   • X_train: {X_train.shape}")
print(f"   • X_test: {X_test.shape}")

# One-hot encoding
num_clases = len(clases)
y_train_cat = keras.utils.to_categorical(y_train, num_clases)
y_test_cat = keras.utils.to_categorical(y_test, num_clases)

# -----------------------
# 7. MODELO SIMPLE Y ROBUSTO
# -----------------------
print(f"\n🏗️  Construyendo modelo CNN 2D simple...")

altura_img = X_train.shape[1]
ancho_img = X_train.shape[2]

model = keras.Sequential([
    # Bloque 1
    layers.Conv2D(16, (3, 3), activation='relu', padding='same',
                  input_shape=(altura_img, ancho_img, 1)),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.25),
    
    # Bloque 2
    layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.MaxPooling2D((2, 2)),
    layers.Dropout(0.3),
    
    # Bloque 3
    layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
    layers.BatchNormalization(),
    layers.Dropout(0.4),
    
    # Global Average Pooling
    layers.GlobalAveragePooling2D(),
    
    # Capa densa simple
    layers.Dense(64, activation='relu'),
    layers.Dropout(0.5),
    
    # Salida
    layers.Dense(num_clases, activation='softmax')
])

# Optimizador simple con LR fijo y bajo
model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.0003),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("\n📋 Resumen del modelo:")
model.summary()

# -----------------------
# 8. ENTRENAR CON VALIDACIÓN
# -----------------------
print("\n🎯 Entrenando modelo...")
print("=" * 70)

# Dividir train en train/val
X_train_split, X_val, y_train_split, y_val = train_test_split(
    X_train, y_train_cat,
    test_size=0.15,
    stratify=y_train,
    random_state=42
)

print(f"   • Training: {X_train_split.shape[0]} muestras")
print(f"   • Validation: {X_val.shape[0]} muestras")
print(f"   • Test: {X_test.shape[0]} muestras")

# Callbacks conservadores
early_stopping = keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=50,
    restore_best_weights=True,
    verbose=1
)

reduce_lr = keras.callbacks.ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=25,
    min_lr=1e-7,
    verbose=1
)

# Entrenar
history = model.fit(
    X_train_split, y_train_split,
    validation_data=(X_val, y_val),
    epochs=300,
    batch_size=8,  # Batch pequeño para dataset pequeño
    verbose=1,
    callbacks=[early_stopping, reduce_lr]
)

# -----------------------
# 9. EVALUACIÓN
# -----------------------
print("\n" + "=" * 70)
print("📊 EVALUACIÓN DEL MODELO")
print("=" * 70)

# Evaluar
train_loss, train_acc = model.evaluate(X_train_split, y_train_split, verbose=0)
val_loss, val_acc = model.evaluate(X_val, y_val, verbose=0)
test_loss, test_acc = model.evaluate(X_test, y_test_cat, verbose=0)

print(f"\n✅ Resultados:")
print(f"   • TRAIN - Loss: {train_loss:.4f} | Accuracy: {train_acc*100:.2f}%")
print(f"   • VAL   - Loss: {val_loss:.4f} | Accuracy: {val_acc*100:.2f}%")
print(f"   • TEST  - Loss: {test_loss:.4f} | Accuracy: {test_acc*100:.2f}%")

# Predicciones
y_pred = model.predict(X_test, verbose=0)
y_pred_clases = np.argmax(y_pred, axis=1)

print(f"\n🔍 Predicciones en Test:")
print(f"{'#':<5} {'Real':<12} {'Pred':<12} {'Conf%':<8} {'✓/✗'}")
print("-" * 45)
for i in range(len(y_test)):
    real = clases[y_test[i]]
    pred = clases[y_pred_clases[i]]
    conf = np.max(y_pred[i]) * 100
    ok = "✓" if y_test[i] == y_pred_clases[i] else "✗"
    print(f"{i+1:<5} {real:<12} {pred:<12} {conf:>5.1f}%   {ok}")

# Accuracy por clase
print(f"\n📈 Precisión por clase:")
for clase_id in range(num_clases):
    mask = y_test == clase_id
    if np.sum(mask) > 0:
        acc = np.sum(y_pred_clases[mask] == y_test[mask]) / np.sum(mask)
        total = np.sum(mask)
        ok = np.sum(y_pred_clases[mask] == y_test[mask])
        print(f"   • {clases[clase_id]:<12}: {acc*100:>5.1f}% ({ok}/{total})")

# -----------------------
# 10. GUARDAR MODELO
# -----------------------
print(f"\n💾 Guardando modelo...")
nombre_modelo = "modelo_emg_cnn2d_simple.keras"
model.save(nombre_modelo)
print(f"   ✓ Modelo guardado: {nombre_modelo}")

# TFLite
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()
with open("modelo_emg_cnn2d_simple.tflite", 'wb') as f:
    f.write(tflite_model)
print(f"   ✓ TFLite guardado: modelo_emg_cnn2d_simple.tflite")

# -----------------------
# 11. VISUALIZACIÓN
# -----------------------
print(f"\n📊 Generando gráficas...")

fig, axes = plt.subplots(2, 3, figsize=(18, 10))

# Loss
ax1 = axes[0, 0]
ax1.plot(history.history['loss'], label='Train', linewidth=2)
ax1.plot(history.history['val_loss'], label='Val', linewidth=2)
ax1.set_title('Pérdida', fontweight='bold')
ax1.set_xlabel('Época')
ax1.set_ylabel('Loss')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Accuracy
ax2 = axes[0, 1]
ax2.plot(history.history['accuracy'], label='Train', linewidth=2)
ax2.plot(history.history['val_accuracy'], label='Val', linewidth=2)
ax2.set_title('Precisión', fontweight='bold')
ax2.set_xlabel('Época')
ax2.set_ylabel('Accuracy')
ax2.legend()
ax2.grid(True, alpha=0.3)

# Comparación
ax3 = axes[0, 2]
accs = [train_acc*100, val_acc*100, test_acc*100]
bars = ax3.bar(['Train', 'Val', 'Test'], accs, 
               color=['#2E86AB', '#A23B72', '#F18F01'], alpha=0.7, edgecolor='black')
ax3.set_ylim(0, 105)
ax3.set_ylabel('Accuracy (%)')
ax3.set_title('Comparación', fontweight='bold')
ax3.grid(True, alpha=0.3, axis='y')
for bar, acc in zip(bars, accs):
    height = bar.get_height()
    ax3.text(bar.get_x() + bar.get_width()/2., height + 1,
             f'{acc:.1f}%', ha='center', va='bottom', fontweight='bold')

# Matriz confusión
from sklearn.metrics import confusion_matrix
import seaborn as sns

ax4 = axes[1, 0]
cm = confusion_matrix(y_test, y_pred_clases)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax4,
            xticklabels=[clases[i] for i in range(num_clases)],
            yticklabels=[clases[i] for i in range(num_clases)],
            linewidths=2, linecolor='white')
ax4.set_title('Matriz de Confusión', fontweight='bold')
ax4.set_xlabel('Predicho')
ax4.set_ylabel('Real')

# Confianzas
ax5 = axes[1, 1]
confs = np.max(y_pred, axis=1) * 100
colors = ['green' if y_test[i] == y_pred_clases[i] else 'red' for i in range(len(y_test))]
ax5.bar(range(len(y_test)), confs, color=colors, alpha=0.7, edgecolor='black')
ax5.axhline(y=50, color='gray', linestyle='--', linewidth=2)
ax5.set_title('Confianza', fontweight='bold')
ax5.set_xlabel('Muestra')
ax5.set_ylabel('Confianza (%)')
ax5.set_ylim(0, 105)
ax5.grid(True, alpha=0.3, axis='y')

# Accuracy por clase
ax6 = axes[1, 2]
accs_clase = []
nombres = []
for i in range(num_clases):
    mask = y_test == i
    if np.sum(mask) > 0:
        acc = np.sum(y_pred_clases[mask] == y_test[mask]) / np.sum(mask) * 100
        accs_clase.append(acc)
        nombres.append(clases[i])

bars = ax6.bar(nombres, accs_clase, 
               color=['#2E86AB', '#A23B72', '#F18F01'], alpha=0.7, edgecolor='black')
ax6.set_ylim(0, 105)
ax6.set_ylabel('Accuracy (%)')
ax6.set_title('Precisión por Clase', fontweight='bold')
ax6.grid(True, alpha=0.3, axis='y')
for bar, acc in zip(bars, accs_clase):
    height = bar.get_height()
    ax6.text(bar.get_x() + bar.get_width()/2., height + 1,
             f'{acc:.0f}%', ha='center', va='bottom', fontweight='bold')

plt.tight_layout()
plt.savefig('resultados_simple.png', dpi=300, bbox_inches='tight')
print(f"   ✓ Gráficas guardadas: resultados_simple.png")
plt.show()

print("\n" + "=" * 70)
print("✅ ENTRENAMIENTO COMPLETADO")
print("=" * 70)
print(f"""
🔧 Configuración Simplificada:

• Arquitectura: 16→32→64 filtros (muy simple)
• Augmentation: x2 moderado (ruido 3%, escala 95-105%)
• Batch size: 8 (óptimo para datasets pequeños)
• Learning rate: 0.0003 fijo (sin decay complejo)
• Dropout: 0.25→0.5 progresivo
• Epochs: 300 con early stopping (patience=50)

📊 Resultados Esperados:
• Val accuracy debería estar >70% desde época 20-30
• Test accuracy objetivo: >80%
• Convergencia estable sin oscilaciones

Si aún no funciona bien, el problema es la CALIDAD de los datos EMG,
no el modelo.
""")