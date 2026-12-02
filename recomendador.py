import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import os
import os
import pandas as pd
## Samuel Martinez NC 0096 NL 39
# Creamos la carpeta 'datos' si no existe
os.makedirs("datos", exist_ok=True)

# Ejercicio No 39: Agrupación de tickets de soporte técnico (Helpdesk)
datos_soporte = {
    "Ticket_ID": [f"SUP-{i:03d}" for i in range(1, 13)],
    "Minutos_Resolucion": [5, 8, 6, 10, 480, 600, 540, 720, 60, 75, 55, 80],
    "Interacciones_Chat": [2, 3, 2, 3, 25, 30, 28, 35, 8, 10, 7, 9],
    "Nivel_Soporte": [
        "Nivel 1 - Password", "Nivel 1 - Acceso", "Nivel 1 - Password", "Nivel 1 - Correo",
        "Nivel 3 - Bug Core", "Nivel 3 - Caída", "Nivel 3 - Servidor", "Nivel 3 - Bug Core",
        "Nivel 2 - Red", "Nivel 2 - Software", "Nivel 2 - Impresora", "Nivel 2 - Red"
    ]
}

df = pd.DataFrame(datos_soporte)
df.to_csv("datos/tickets_soporte.csv", index=False)

print("--- DATOS ORIGINALES DE TICKETS DE SOPORTE ---")
print(df.head(6))
# Paso 3: Selección y estandarización de variables
# Seleccionamos solo las variables numéricas para entrenar el modelo
X = df[["Minutos_Resolucion", "Interacciones_Chat"]]

# Estandarizamos los datos (Media = 0, Desviación estándar = 1)
scaler = StandardScaler()
X_escalado = scaler.fit_transform(X)
# Paso 4: Entrenamiento del Modelo K-Means
# Definimos 3 grupos (clusters) de complejidad de tickets
modelo_kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)

# Entrenamos el modelo y asignamos cada ticket a un grupo
df["Segmento"] = modelo_kmeans.fit_predict(X_escalado)

print("\n--- TICKETS AGRUPADOS POR EL MODELO ---")
print(df[["Ticket_ID", "Minutos_Resolucion", "Interacciones_Chat", "Segmento"]])
# Paso 5: Motor de Asignación y Acción de Soporte
# Diccionario de acciones estratégicas por segmento detectado
# (Nota: Verifica qué número de grupo asigna K-Means a los tiempos bajos, medios y altos)
catalogo_acciones = {
    0: "Resolución Rápida: Automatizar con Chatbot / Base de Conocimiento (Nivel 1)",
    1: "Incidencia Crítica: Escalar inmediato a Ingeniería y Asignar Especialista (Nivel 3)",
    2: "Soporte Estándar: Asignar a Técnico Especializado con seguimiento (Nivel 2)"
}

# Mapeamos la acción según el segmento asignado
df["Accion_Recomendada"] = df["Segmento"].map(catalogo_acciones)

print("\n--- SISTEMA DE ENRUTAMIENTO DE TICKETS ACTIVO ---")
for _, fila in df.iterrows():
    print(f"Ticket {fila['Ticket_ID']} (Grupo {fila['Segmento']}) -> Acción: {fila['Accion_Recomendada']}")
# Paso 6: Visualización Gráfica de los Clústeres
plt.figure(figsize=(9, 6))
sns.scatterplot(
    data=df,
    x="Interacciones_Chat",
    y="Minutos_Resolucion",
    hue="Segmento",
    palette="viridis",
    s=150
)

plt.title("Agrupación de Tickets de Soporte Técnico (Helpdesk) 0096", fontsize=14)
plt.xlabel("Interacciones en el Chat (Mensajes)", fontsize=11)
plt.ylabel("Tiempo de Resolución (Minutos)", fontsize=11)
plt.legend(title="Clúster Asignado")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()
print("Samuel Martinez NC 0096")