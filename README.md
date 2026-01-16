🌱 Plant Disease Detection API

Detección de enfermedades en plantas usando Deep Learning (CNN + FastAPI)

📌 Descripción general

Este proyecto implementa una API REST para la detección automática de enfermedades en plantas a partir de imágenes de hojas.
La API está desarrollada con FastAPI y utiliza un modelo de Redes Neuronales Convolucionales (CNN) entrenado con TensorFlow/Keras.

El sistema recibe una imagen, la procesa y devuelve:

🦠 Nombre de la enfermedad detectada

📊 Nivel de confianza de la predicción

El modelo fue entrenado utilizando el dataset New Plant Diseases Dataset (Augmented) de Kaggle, ampliamente utilizado en investigaciones académicas.

🚀 API en producción

La API se encuentra desplegada y funcionando en Railway:

🔗 Swagger UI (documentación interactiva):
👉 https://web-production-17ff6.up.railway.app/docs

Desde esta interfaz puedes:

Subir imágenes

Probar el endpoint /predict

Ver las respuestas en tiempo real

🧠 Dataset utilizado

Nombre: New Plant Diseases Dataset (Augmented)
Fuente: Kaggle
🔗 https://www.kaggle.com/datasets/vipoooool/new-plant-diseases-dataset

📊 Características del dataset

~87,000 imágenes

38 clases (plantas sanas y enfermas)

Diferentes cultivos: manzana, papa, tomate, uva, maíz, entre otros

Imágenes aumentadas (rotaciones, escalados, etc.)

Resolución uniforme y etiquetas bien definidas

Este dataset es considerado un estándar académico para clasificación de enfermedades en plantas.

🗂️ Estructura del proyecto
```
📦 proyecto
 ┣ 📂 __pycache__/
 ┣ 📄 principal.py
 ┣ 📄 cnn_plantas.h5
 ┣ 📄 class_names.json
 ┣ 📄 requisitos.txt
 ┗ 📄 README.md
```
📄 Descripción de archivos
Archivo	Descripción
principal.py	Código principal de la API FastAPI
cnn_plantas.h5	Modelo CNN entrenado con TensorFlow
class_names.json	Mapeo de índices a nombres de clases
requisitos.txt	Dependencias del proyecto
__pycache__	Archivos compilados de Python
⚙️ Tecnologías utilizadas

Python 3.10

FastAPI

TensorFlow / Keras

NumPy

Pillow (PIL)

Uvicorn

Railway (deploy)

📡 Endpoint disponible
🔍 POST /predict

Descripción:
Recibe una imagen de una hoja de planta y devuelve la enfermedad detectada junto con la probabilidad.

📥 Request

Tipo: multipart/form-data

Parámetro:

file: imagen (.jpg, .png, etc.)

📤 Response (JSON)
{
  "disease": "Tomato___Late_blight",
  "confidence": 0.9874
}

🧪 Flujo interno de predicción

Se recibe la imagen desde el cliente

Se convierte a formato RGB

Se redimensiona según la entrada del modelo

Normalización de píxeles (0–1)

Predicción con el modelo CNN

Se obtiene la clase con mayor probabilidad

Se devuelve el resultado en formato JSON

📦 Instalación local
1️⃣ Clonar el repositorio
git clone https://github.com/tu-usuario/plant-disease-api.git
cd plant-disease-api

2️⃣ Crear entorno virtual (opcional)
python -m venv venv
source venv/bin/activate

3️⃣ Instalar dependencias
pip install -r requisitos.txt

4️⃣ Ejecutar la API
uvicorn principal:app --reload


📍 Accede a:

http://localhost:8000/docs


📚 Uso académico

Este proyecto es ideal para:

Proyectos universitarios

Cursos de Inteligencia Artificial

Visión por Computadora

Agricultura de precisión

Trabajos de investigación

👨‍💻 Autor

Daniel Gonzales Palma
Proyecto académico – Deep Learning aplicado a agricultura 🌾
