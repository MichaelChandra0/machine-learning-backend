from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from schemas import PredictionInput, PredictionOutput
from ml_model import jalankan_prediksi

app = FastAPI(
    title="API Klasifikasi Risiko Hipertensi",
    description="Backend prediksi risiko hipertensi berbasis Logistic Regression Manual (Original Code)",
    version="1.0.0",
)

# Izinkan akses dari Frontend React (Vite maupun Create React App)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "https://pantauhipertensi.vercel.app",
        "https://analisahipertensi.vercel.app",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root():
    return {
        "status": "online",
        "pesan": "Server Backend Klasifikasi Risiko Hipertensi aktif!",
    }


@app.post("/predict", response_model=PredictionOutput)
def predict_hypertension(data: PredictionInput):
    # Validasi khusus: Mode 2 dan 3 wajib menyertakan sysBP dan diaBP
    if data.mode in [2, 3] and (data.sysBP is None or data.diaBP is None):
        raise HTTPException(
            status_code=400,
            detail="Pada Mode 2 dan Mode 3, tekanan darah sistolik (sysBP) dan diastolik (diaBP) wajib diisi.",
        )

    hasil = jalankan_prediksi(data)
    return hasil
