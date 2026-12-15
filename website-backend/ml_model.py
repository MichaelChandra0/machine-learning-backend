import os
import json
import math
import numpy as np
from schemas import PredictionInput

# Cari lokasi folder models/ secara otomatis relatif terhadap folder backend/
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")

# Muat ketiga model JSON sekali saat server menyala
models_json = {}
for mode in [1, 2, 3]:
    file_path = os.path.join(MODELS_DIR, f"model_mode{mode}.json")
    with open(file_path, "r") as f:
        models_json[mode] = json.load(f)


def hitung_kategori_bmi(bmi: float) -> str:
    if bmi < 18.5:
        return "Berat Badan Kurang (Underweight)"
    elif bmi < 25.0:
        return "Normal"
    elif bmi < 30.0:
        return "Berat Badan Berlebih (Overweight)"
    else:
        return "Obesitas"


def jalankan_prediksi(data: PredictionInput) -> dict:
    model = models_json[data.mode]
    feature_list = model["features"]
    imputers = model["imputers"]
    means = np.array(model["means"], dtype=float)
    stds = np.array(model["stds"], dtype=float)
    weights = np.array(model["weights"], dtype=float)
    bias = float(model["bias"])

    # 1. Hitung BMI otomatis & terapkan aturan klinis rokok
    bmi = data.berat_kg / ((data.tinggi_cm / 100.0) ** 2)
    cigs_per_day = data.cigsPerDay
    if data.currentSmoker == 0:
        cigs_per_day = 0.0
    elif data.currentSmoker == 1 and (cigs_per_day is None or cigs_per_day == 0):
        cigs_per_day = imputers["cigsPerDay"]

    raw_input = {
        "male": data.male,
        "age": data.age,
        "currentSmoker": data.currentSmoker,
        "cigsPerDay": cigs_per_day,
        "diabetes": data.diabetes,
        "BMI": bmi,
        "sysBP": data.sysBP,
        "diaBP": data.diaBP,
        "heartRate": data.heartRate,
        "totChol": data.totChol,
        "glucose": data.glucose,
    }

    # 2. Susun vektor fitur & tambal input kosong dengan nilai dari JSON
    x_vec = []
    fitur_ditambal = []
    for col in feature_list:
        val = raw_input.get(col)
        if val is None or (isinstance(val, float) and math.isnan(val)):
            val = imputers[col]
            fitur_ditambal.append(f"{col} ({val})")
        x_vec.append(float(val))

    x_arr = np.array(x_vec, dtype=float)

    # 3. Z-Score Scaling manual
    x_scaled = (x_arr - means) / stds

    # 4. Rumus Logistic Regression (Dot Product + Sigmoid)
    z = float(np.clip(np.dot(x_scaled, weights) + bias, -500, 500))
    probabilitas = 1.0 / (1.0 + math.exp(-z))
    persen = round(probabilitas * 100, 2)

    # 5. Pembagian 3 Tingkat Risiko & Saran Medis Singkat
    if persen < 40:
        kategori = "Risiko Rendah"
        saran = "Kondisi Anda tergolong aman. Pertahankan pola makan seimbang, rutin berolahraga, dan cek tekanan darah secara berkala."
    elif persen <= 70:
        kategori = "Risiko Sedang"
        saran = "Waspada, terdapat beberapa faktor pemicu hipertensi. Kurangi konsumsi garam berlebih, hindari rokok, kelola stres, dan pantau tekanan darah secara rutin."
    else:
        kategori = "Risiko Tinggi"
        saran = "Peluang risiko hipertensi tergolong tinggi. Segera periksakan tekanan darah Anda ke dokter, puskesmas, atau fasilitas kesehatan terdekat untuk evaluasi lebih lanjut."

    return {
        "mode_digunakan": model["nama"],
        "bmi": round(bmi, 1),
        "kategori_bmi": hitung_kategori_bmi(bmi),
        "probabilitas_persen": persen,
        "kategori_risiko": kategori,
        "saran_kesehatan": saran,
        "fitur_ditambal_otomatis": fitur_ditambal,
    }
