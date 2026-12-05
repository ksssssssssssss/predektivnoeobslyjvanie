"""REST API предиктивного обслуживания (FastAPI)."""
import time
from contextlib import asynccontextmanager
from typing import Literal
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.utils.features import build_features, to_frame
from src.utils.model_io import load_model

STATE = {}


@asynccontextmanager
async def lifespan(app):
    STATE["model"], STATE["meta"] = load_model()
    yield
    STATE.clear()


app = FastAPI(title="Predictive Maintenance API", version="1.0.0", lifespan=lifespan)


class SensorReading(BaseModel):
    type: Literal["L", "M", "H"] = Field(description="Класс качества продукта")
    air_temp_k: float = Field(ge=273, le=330, description="Температура воздуха, K")
    process_temp_k: float = Field(ge=273, le=350, description="Температура процесса, K")
    rot_speed_rpm: float = Field(gt=0, le=5000, description="Скорость вращения, об/мин")
    torque_nm: float = Field(ge=0, le=200, description="Крутящий момент, Н·м")
    tool_wear_min: float = Field(ge=0, le=1000, description="Износ инструмента, мин")


class Prediction(BaseModel):
    failure_probability: float
    failure_predicted: bool
    threshold: float
    model: str
    latency_ms: float


def predict_one(r: SensorReading) -> Prediction:
    t0 = time.perf_counter()
    X = to_frame(build_features(r.type, r.air_temp_k, r.process_temp_k, r.rot_speed_rpm,
                                r.torque_nm, r.tool_wear_min))
    p = float(STATE["model"].predict_proba(X)[0, 1])
    thr = STATE["meta"]["threshold"]
    return Prediction(failure_probability=round(p, 4), failure_predicted=p >= thr, threshold=thr,
                      model=STATE["meta"]["model"], latency_ms=round((time.perf_counter() - t0) * 1000, 3))


@app.get("/health")
def health():
    return {"status": "ok", "model": STATE["meta"]["model"], "threshold": STATE["meta"]["threshold"]}


@app.post("/predict", response_model=Prediction)
def predict(reading: SensorReading):
    return predict_one(reading)


@app.post("/predict/batch")
def predict_batch(readings: list[SensorReading]):
    if not 0 < len(readings) <= 1000:
        raise HTTPException(422, "Размер батча должен быть от 1 до 1000")
    return [predict_one(r) for r in readings]
