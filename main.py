import json
import os
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel

API_KEY = os.getenv("API_KEY", "ganti-dengan-kunci-kamu")

model = joblib.load("fraud_hgb.joblib")
meta = json.load(open("fraud_hgb_meta.json"))

app = FastAPI(title="Fraud Scoring API")


class Pengajuan(BaseModel):
    # Wajib diisi
    income: float
    name_email_similarity: float
    customer_age: int
    days_since_request: float
    payment_type: str
    zip_count_4w: int
    velocity_6h: float
    velocity_24h: float
    velocity_4w: float
    bank_branch_count_8w: int
    date_of_birth_distinct_emails_4w: int
    employment_status: str
    credit_risk_score: int
    email_is_free: int
    housing_status: str
    phone_home_valid: int
    phone_mobile_valid: int
    has_other_cards: int
    proposed_credit_limit: float
    foreign_request: int
    source: str
    device_os: str
    keep_alive_session: int
    # Boleh kosong (null)
    prev_address_months_count: Optional[float] = None
    current_address_months_count: Optional[float] = None
    intended_balcon_amount: Optional[float] = None
    bank_months_count: Optional[float] = None
    session_length_in_minutes: Optional[float] = None
    device_distinct_emails_8w: Optional[float] = None


def tambah_fitur(d):
    d = d.copy()
    d["log_bank_branch_8w"] = np.log1p(d["bank_branch_count_8w"])
    d["log_days_since_request"] = np.log1p(d["days_since_request"])
    d["limit_tinggi"] = (d["proposed_credit_limit"] >= 1500).astype(int)
    d["nama_email_rendah"] = (d["name_email_similarity"] < 0.2).astype(int)
    d["rasio_velocity_6h_24h"] = d["velocity_6h"] / d["velocity_24h"]
    d["rasio_velocity_24h_4w"] = d["velocity_24h"] / d["velocity_4w"]
    d["total_bulan_alamat"] = (
        d["current_address_months_count"].fillna(0)
        + d["prev_address_months_count"].fillna(0)
    )
    kolom_cek = ["intended_balcon_amount", "prev_address_months_count",
                 "bank_months_count", "current_address_months_count",
                 "session_length_in_minutes", "device_distinct_emails_8w"]
    d["jumlah_kolom_hilang"] = d[kolom_cek].isna().sum(axis=1)
    return d


@app.post("/predict")
def predict(data: Pengajuan, x_api_key: Optional[str] = Header(default=None)):
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="API key tidak valid")

    baris = {k: (np.nan if v is None else v) for k, v in data.model_dump().items()}
    df = pd.DataFrame([baris])
    for col in ["intended_balcon_amount", "prev_address_months_count", "bank_months_count"]:
        df[col + "_hilang"] = df[col].isna().astype(int)
    df = tambah_fitur(df)

    skor = float(model.predict_proba(df[meta["fitur_model"]])[:, 1][0])
    return {
        "model_name": meta["model_name"],
        "model_version": meta["model_version"],
        "fraud_score": skor,
        "is_fraud": bool(skor >= meta["threshold"]),
        "threshold": meta["threshold"],
    }