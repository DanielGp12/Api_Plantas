from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import tensorflow as tf
import numpy as np
from PIL import Image
import io, json, os

# ─────────────────────────────
# FASTAPI APP
app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─────────────────────────────
# CARGAR MODELO CNN
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "cnn_plantas.h5")
CLASS_NAMES_PATH = os.path.join(BASE_DIR, "class_names.json")

model = tf.keras.models.load_model(MODEL_PATH)

with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
    CLASS_NAMES = json.load(f)

print("✅ Modelo y clases cargados correctamente")

# ─────────────────────────────
# FUNCIÓN DE PREDICCIÓN

def predict_disease(img: Image.Image):
    try:
        # Detectar tamaño de entrada del modelo
        input_shape = model.input_shape  # (None, H, W, C)
        _, h, w, _ = input_shape
        target_size = (w or 224, h or 224)

        img = img.resize(target_size)
        arr = np.array(img).astype(np.float32) / 255.0

        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)

        arr = np.expand_dims(arr, axis=0)

        preds = model.predict(arr)
        preds = preds[0]

        idx = int(np.argmax(preds))
        confidence = float(preds[idx])

        if isinstance(CLASS_NAMES, list):
            disease = CLASS_NAMES[idx]
        elif isinstance(CLASS_NAMES, dict):
            inv = {int(v): k for k, v in CLASS_NAMES.items()}
            disease = inv.get(idx, str(idx))
        else:
            disease = str(idx)

        return disease, confidence

    except Exception as e:
        print("❌ Error en predict_disease:", e)
        return "unknown", 0.0

# ─────────────────────────────
# ENDPOINT PRINCIPAL
@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        image_bytes = await file.read()
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")

        disease, confidence = predict_disease(img)

        return {
            "disease": disease,
            "confidence": round(confidence, 4)
        }

    except Exception as e:
        print("❌ Error en /predict:", e)
        return {"error": str(e)}
