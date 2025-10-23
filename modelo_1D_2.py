import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import os

# -----------------------
# 1. CARGAR DATOS DE MÚLTIPLES PERSONAS
# -----------------------
print("=" * 70)
print("🧠 MODELO CNN PARA CLASIFICACIÓN DE SEÑALES EMG")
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
print(f"   • Personas cargadas: {len(X_total)}")
print(f"   • Muestras por persona: ~{len(X) // len(X_total)}")

# -----------------------
# 2. DIVIDIR DATOS BALANCEADOS (90/10)
# -----------------------
print(f"\n✂️  Dividiendo datos de forma balanceada (90/10):")

# Separar muestras por clase
X_por_clase = {}
indices_por_clase = {}

for clase_id in clases.keys():
    indices = np.where(y == clase_id)[0]
    X_por_clase[clase_id] = X[indices]
    indices_por_clase[clase_id] = indices
    print(f"   • Clase {clase_id} ({clases[clase_id]}): {len(indices)} muestras totales")

# Crear conjuntos balanceados
X_train_list = []
y_train_list = []
X_test_list = []
y_test_list = []

for clase_id in clases.keys():
    X_clase = X_por_clase[clase_id]
    n_muestras = len(X_clase)
    
    # Forzar: 90 train, 10 test (para 100 muestras por clase)
    n_train = 90
    n_test = 10
    
    if n_muestras < 100:
        print(f"      ⚠️ {clases[clase_id]}: Solo {n_muestras} muestras (se esperaban 100)")
        n_train = int(n_muestras * 0.9)
        n_test = n_muestras - n_train
    
    print(f"      → {clases[clase_id]}: {n_train} train, {n_test} test (de {n_muestras} totales)")
    
    # Dividir y agregar a las listas
    X_train_list.append(X_clase[:n_train])
    y_train_list.extend([clase_id] * n_train)
    
    X_test_list.append(X_clase[n_train:n_train+n_test])
    y_test_list.extend([clase_id] * n_test)

# Concatenar todas las clases
X_train = np.concatenate(X_train_list, axis=0)
y_train = np.array(y_train_list)
X_test = np.concatenate(X_test_list, axis=0)
y_test = np.array(y_test_list)

print(f"\n✓ Datos divididos balanceadamente:")
print(f"   • X_train: {X_train.shape} → {len(X_train)} muestras")
print(f"   • y_train: {y_train.shape} → {len(y_train)} etiquetas")
print(f"   • y_train distribución:", {clases[i]: np.sum(y_train == i) for i in clases.keys()})
print(f"   • X_test: {X_test.shape} → {len(X_test)} muestras")
print(f"   • y_test: {y_test.shape} → {len(y_test)} etiquetas")
print(f"   • y_test distribución:", {clases[i]: np.sum(y_test == i) for i in clases.keys()})

# Verificar que coincidan
assert len(X_train) == len(y_train), f"ERROR: X_train ({len(X_train)}) != y_train ({len(y_train)})"
assert len(X_test) == len(y_test), f"ERROR: X_test ({len(X_test)}) != y_test ({len(y_test)})"
print("\n✅ Verificación: Tamaños de X e y coinciden correctamente")

# -----------------------
# 3. PREPARAR DATOS PARA CNN 1D
# -----------------------
# Reshape para CNN: (muestras, longitud_señal, 1)
X_train = X_train.reshape(X_train.shape[0], X_train.shape[1], 1)
X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

print(f"\n🔄 Datos redimensionados para CNN 1D:")
print(f"   • X_train: {X_train.shape}")
print(f"   • X_test: {X_test.shape}")

# Convertir etiquetas a one-hot encoding
num_clases = len(clases)
y_train_cat = keras.utils.to_categorical(y_train, num_clases)
y_test_cat = keras.utils.to_categorical(y_test, num_clases)

print(f"   • y_train: {y_train_cat.shape}")
print(f"   • y_test: {y_test_cat.shape}")

# -----------------------
# 4. CREAR MODELO CNN 1D
# -----------------------
print(f"\n🏗️  Construyendo modelo CNN 1D...")

longitud_señal = X_train.shape[1]

model = keras.Sequential([
    # Capa 1: Convolución + ReLU + MaxPooling
    layers.Conv1D(filters=32, kernel_size=5, activation='relu', 
                  input_shape=(longitud_señal, 1), padding='same'),
    layers.MaxPooling1D(pool_size=2),
    layers.Dropout(0.2),
    
    # Capa 2: Convolución + ReLU + MaxPooling
    layers.Conv1D(filters=64, kernel_size=5, activation='relu', padding='same'),
    layers.MaxPooling1D(pool_size=2),
    layers.Dropout(0.2),
    
    # Capa 3: Convolución + ReLU + MaxPooling
    layers.Conv1D(filters=128, kernel_size=3, activation='relu', padding='same'),
    layers.MaxPooling1D(pool_size=2),
    layers.Dropout(0.3),
    
    # Aplanar para capas densas
    layers.Flatten(),
    
    # Capas densas
    layers.Dense(128, activation='relu'),
    layers.Dropout(0.4),
    layers.Dense(64, activation='relu'),
    layers.Dropout(0.3),
    
    # Capa de salida (softmax para clasificación multiclase)
    layers.Dense(num_clases, activation='softmax')
])

# Compilar modelo
model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)

print("\n📋 Resumen del modelo:")
model.summary()

# -----------------------
# 5. ENTRENAR MODELO
# -----------------------
print("\n🎯 Entrenando modelo...")
print("=" * 70)

# Callbacks para mejor entrenamiento
early_stopping = keras.callbacks.EarlyStopping(
    monitor='loss',
    patience=20,
    restore_best_weights=True
)

# Entrenar
history = model.fit(
    X_train, y_train_cat,
    epochs=100,
    batch_size=8,
    verbose=1,
    callbacks=[early_stopping]
)

# -----------------------
# 6. EVALUAR MODELO
# -----------------------
print("\n" + "=" * 70)
print("📊 EVALUACIÓN DEL MODELO")
print("=" * 70)

# Evaluar en conjunto de test
test_loss, test_acc = model.evaluate(X_test, y_test_cat, verbose=0)
print(f"\n✅ Resultados en conjunto de TEST (30 muestras):")
print(f"   • Pérdida (Loss): {test_loss:.4f}")
print(f"   • Precisión (Accuracy): {test_acc*100:.2f}%")

# Predicciones
y_pred = model.predict(X_test, verbose=0)
y_pred_clases = np.argmax(y_pred, axis=1)

print(f"\n🔍 Predicciones detalladas:")
print(f"{'Muestra':<10} {'Real':<15} {'Predicho':<15} {'Confianza':<12} {'Correcto':<10}")
print("-" * 70)
for i in range(len(y_test)):
    real_nombre = clases[y_test[i]]
    pred_nombre = clases[y_pred_clases[i]]
    confianza = np.max(y_pred[i]) * 100
    correcto = "✓" if y_test[i] == y_pred_clases[i] else "✗"
    print(f"{i+1:<10} {real_nombre:<15} {pred_nombre:<15} {confianza:>6.2f}%      {correcto:<10}")

# Calcular accuracy por clase
print(f"\n📈 Precisión por clase:")
for clase_id, nombre_clase in clases.items():
    mask = y_test == clase_id
    if np.sum(mask) > 0:
        acc_clase = np.sum(y_pred_clases[mask] == y_test[mask]) / np.sum(mask)
        print(f"   • {nombre_clase}: {acc_clase*100:.2f}%")

# -----------------------
# 7. GUARDAR MODELO
# -----------------------
print(f"\n💾 Guardando modelo...")
nombre_modelo = f"modelo_emg_cnn_{len(clases)}clases_5personas.h5"
model.save(nombre_modelo)
print(f"   ✓ Modelo guardado: {nombre_modelo}")

# Guardar también en formato TensorFlow Lite (opcional, para microcontroladores)
converter = tf.lite.TFLiteConverter.from_keras_model(model)
tflite_model = converter.convert()
nombre_tflite = f"modelo_emg_cnn_{len(clases)}clases_5personas.tflite"
with open(nombre_tflite, 'wb') as f:
    f.write(tflite_model)
print(f"   ✓ Modelo TFLite guardado: {nombre_tflite}")

# -----------------------
# 8. VISUALIZAR RESULTADOS
# -----------------------
print(f"\n📊 Generando gráficas...")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# Gráfica 1: Pérdida durante entrenamiento
ax1 = axes[0, 0]
ax1.plot(history.history['loss'], linewidth=2, color='#004E89')
ax1.set_title('Pérdida durante Entrenamiento', fontweight='bold')
ax1.set_xlabel('Época')
ax1.set_ylabel('Pérdida')
ax1.grid(True, alpha=0.3)

# Gráfica 2: Precisión durante entrenamiento
ax2 = axes[0, 1]
ax2.plot(history.history['accuracy'], linewidth=2, color='#00A896')
ax2.set_title('Precisión durante Entrenamiento (5 personas)', fontweight='bold')
ax2.set_xlabel('Época')
ax2.set_ylabel('Precisión')
ax2.grid(True, alpha=0.3)

# Gráfica 3: Matriz de confusión
from sklearn.metrics import confusion_matrix
import seaborn as sns

ax3 = axes[1, 0]
cm = confusion_matrix(y_test, y_pred_clases)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax3,
            xticklabels=[clases[i] for i in range(num_clases)],
            yticklabels=[clases[i] for i in range(num_clases)])
ax3.set_title('Matriz de Confusión', fontweight='bold')
ax3.set_xlabel('Predicho')
ax3.set_ylabel('Real')

# Gráfica 4: Predicciones con confianza
ax4 = axes[1, 1]
confianzas = np.max(y_pred, axis=1) * 100
colores = ['green' if y_test[i] == y_pred_clases[i] else 'red' 
           for i in range(len(y_test))]
ax4.bar(range(len(y_test)), confianzas, color=colores, alpha=0.7, edgecolor='black')
ax4.axhline(y=50, color='gray', linestyle='--', linewidth=1)
ax4.set_title('Confianza de Predicciones', fontweight='bold')
ax4.set_xlabel('Muestra de Test')
ax4.set_ylabel('Confianza (%)')
ax4.set_ylim(0, 100)
ax4.grid(True, alpha=0.3, axis='y')
ax4.legend(['Umbral 50%', 'Correcta', 'Incorrecta'], loc='lower right')

plt.tight_layout()
plt.savefig('resultados_cnn_emg_5personas.png', dpi=300, bbox_inches='tight')
print(f"   ✓ Gráficas guardadas: resultados_cnn_emg_5personas.png")
plt.show()

# -----------------------
# 9. CÓDIGO PARA USAR EL MODELO
# -----------------------
print("\n" + "=" * 70)
print("📝 CÓDIGO PARA USAR EL MODELO ENTRENADO")
print("=" * 70)
print(f"""
# Cargar modelo guardado
import numpy as np
from tensorflow import keras

model = keras.models.load_model('{nombre_modelo}')

# Hacer predicción con nueva señal
# señal_nueva debe tener forma: (1, {longitud_señal}, 1)
señal_nueva = np.random.rand(1, {longitud_señal}, 1)  # Ejemplo

prediccion = model.predict(señal_nueva)
clase_predicha = np.argmax(prediccion)
confianza = np.max(prediccion) * 100

clases = {clases}
print(f"Gesto predicho: {{clases[clase_predicha]}}")
print(f"Confianza: {{confianza:.2f}}%")
""")

print("\n✅ ENTRENAMIENTO COMPLETADO CON DATOS DE 5 PERSONAS")
print("=" * 70)