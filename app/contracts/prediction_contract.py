# app/contracts/prediction_contract.py
# Pydantic BaseModel — defines all input fields, validators, error messages

from pydantic import BaseModel, Field, field_validator
from typing import Annotated


class PredictionContract(BaseModel):
    tenure: Annotated[int, Field(ge=0, le=72,
        description="Months customer has been with company")]
    MonthlyCharges: Annotated[float, Field(gt=0.0, le=200.0,
        description="Current monthly charge in USD")]
    TotalCharges: Annotated[float, Field(gt=0.0,
        description="Total charges since account start")]
    Contract: Annotated[int, Field(ge=0, le=2,
        description="0=Month-to-month, 1=One year, 2=Two year")]
    InternetService: Annotated[int, Field(ge=0, le=2,
        description="0=DSL, 1=Fiber optic, 2=No")]
    PaymentMethod: Annotated[int, Field(ge=0, le=3,
        description="0=Bank transfer, 1=Credit card, 2=Electronic, 3=Mailed")]

    @field_validator("TotalCharges")
    @classmethod
    def total_must_be_gte_monthly(cls, v, info):
        monthly = info.data.get("MonthlyCharges", 0)
        if v < monthly:
            raise ValueError("TotalCharges must be >= MonthlyCharges")
        return v
