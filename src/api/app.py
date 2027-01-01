"""REST API скоринговой модели."""

from contextlib import asynccontextmanager
from typing import Annotated, Literal

from fastapi import FastAPI, Request
from pydantic import BaseModel, ConfigDict, Field

from src.models.predict import Predictor

# Ограничения для истории платежей
PaymentStatus = Annotated[int, Field(ge=-2, le=9)]

PaymentAmount = Annotated[float, Field(ge=0)]


class ClientData(BaseModel):
    """Входные данные клиента."""

    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        allow_inf_nan=False,
    )

    # Основные характеристики клиента
    LIMIT_BAL: float = Field(gt=0)
    SEX: int = Field(ge=1, le=2)
    EDUCATION: int = Field(ge=0, le=6)
    MARRIAGE: int = Field(ge=0, le=3)
    AGE: int = Field(ge=18, le=100)

    # История погашения задолженности
    PAY_0: PaymentStatus
    PAY_2: PaymentStatus
    PAY_3: PaymentStatus
    PAY_4: PaymentStatus
    PAY_5: PaymentStatus
    PAY_6: PaymentStatus

    # Суммы счетов, включая возможную переплату
    BILL_AMT1: float
    BILL_AMT2: float
    BILL_AMT3: float
    BILL_AMT4: float
    BILL_AMT5: float
    BILL_AMT6: float

    # Суммы внесенных платежей
    PAY_AMT1: PaymentAmount
    PAY_AMT2: PaymentAmount
    PAY_AMT3: PaymentAmount
    PAY_AMT4: PaymentAmount
    PAY_AMT5: PaymentAmount
    PAY_AMT6: PaymentAmount


class Prediction(BaseModel):
    """Результат прогнозирования."""

    default_probability: float = Field(ge=0, le=1)

    default_prediction: Literal[0, 1]

    threshold: float = Field(ge=0, le=1)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Загрузка модели при запуске сервиса."""

    app.state.predictor = Predictor()

    yield


app = FastAPI(
    title="Credit Scoring API",
    description="Прогнозирование вероятности дефолта клиента в следующем месяце.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health(request: Request):
    """Проверка готовности модели."""

    return {
        "status": "ok",
        "threshold": request.app.state.predictor.threshold,
    }


@app.post("/predict", response_model=Prediction)
def predict(data: ClientData, request: Request):
    """Прогнозирование вероятности дефолта клиента."""

    return request.app.state.predictor.predict(data.model_dump())
