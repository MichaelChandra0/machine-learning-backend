from pydantic import BaseModel, Field
from typing import Optional


class PredictionInput(BaseModel):
    mode: int = Field(
        ...,
        ge=1,
        le=3,
        description="Pilihan mode: 1 (Tanpa Alat), 2 (Tensi & Nadi), 3 (Lengkap)",
    )
    male: int = Field(..., ge=0, le=1, description="0 = Perempuan, 1 = Laki-laki")
    age: float = Field(..., gt=0, lt=120, description="Usia dalam tahun")
    berat_kg: float = Field(..., gt=20, lt=300, description="Berat badan dalam kg")
    tinggi_cm: float = Field(..., gt=50, lt=250, description="Tinggi badan dalam cm")
    currentSmoker: int = Field(
        ..., ge=0, le=1, description="0 = Tidak merokok, 1 = Perokok aktif"
    )
    cigsPerDay: Optional[float] = Field(
        None, ge=0, description="Jumlah rokok per hari (opsional)"
    )
    diabetes: int = Field(0, ge=0, le=1, description="0 = Tidak diabetes, 1 = Diabetes")

    # Opsional (untuk Mode 2 & Mode 3)
    sysBP: Optional[float] = Field(
        None, gt=40, lt=300, description="Tekanan darah sistolik (mmHg)"
    )
    diaBP: Optional[float] = Field(
        None, gt=20, lt=200, description="Tekanan darah diastolik (mmHg)"
    )
    heartRate: Optional[float] = Field(
        None, gt=20, lt=250, description="Detak jantung per menit"
    )

    # Opsional (khusus Mode 3)
    totChol: Optional[float] = Field(
        None, gt=50, lt=700, description="Kolesterol total (mg/dL)"
    )
    glucose: Optional[float] = Field(
        None, gt=20, lt=600, description="Gula darah (mg/dL)"
    )


class PredictionOutput(BaseModel):
    mode_digunakan: str
    bmi: float
    kategori_bmi: str
    probabilitas_persen: float
    kategori_risiko: str
    saran_kesehatan: str
    fitur_ditambal_otomatis: list[str]
