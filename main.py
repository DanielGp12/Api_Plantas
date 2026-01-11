from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import tensorflow as tf
import numpy as np
from PIL import Image
import io, json

# ─────────────────────────────
# APP
# ─────────────────────────────
app = FastAPI(title="API Clasificación de Plantas")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─────────────────────────────
# CARGAR MODELO Y CLASES
# ─────────────────────────────
model = tf.keras.models.load_model("cnn_plantas.h5")

with open("class_names.json") as f:
    class_names = json.load(f)

# ─────────────────────────────
# PREPROCESS
# ─────────────────────────────
def preprocess_image(image: Image.Image):
    image = image.resize((224, 224))  # AJUSTA si tu CNN usa otro tamaño
    image = np.array(image) / 255.0
    image = np.expand_dims(image, axis=0)
    return image

# ─────────────────────────────
# ENDPOINT
# ─────────────────────────────
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image_bytes = await file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

    tensor = preprocess_image(image)
    preds = model.predict(tensor)[0]

    idx = int(np.argmax(preds))
    confidence = float(preds[idx])

    return {
        "class": class_names[idx],
        "confidence": confidence
    }
