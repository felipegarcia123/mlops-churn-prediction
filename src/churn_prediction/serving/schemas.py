"""Pydantic schemas for the API."""

from pydantic import BaseModel, Field


class CustomerInput(BaseModel):
    """Input schema for a single customer prediction."""

    gender: str = Field(examples=["Male"])
    SeniorCitizen: int = Field(ge=0, le=1, examples=[0])
    Partner: str = Field(examples=["Yes"])
    Dependents: str = Field(examples=["No"])
    tenure: int = Field(ge=0, examples=[12])
    PhoneService: str = Field(examples=["Yes"])
    MultipleLines: str = Field(examples=["No"])
    InternetService: str = Field(examples=["Fiber optic"])
    OnlineSecurity: str = Field(examples=["No"])
    OnlineBackup: str = Field(examples=["Yes"])
    DeviceProtection: str = Field(examples=["No"])
    TechSupport: str = Field(examples=["No"])
    StreamingTV: str = Field(examples=["No"])
    StreamingMovies: str = Field(examples=["No"])
    Contract: str = Field(examples=["Month-to-month"])
    PaperlessBilling: str = Field(examples=["Yes"])
    PaymentMethod: str = Field(examples=["Electronic check"])
    MonthlyCharges: float = Field(ge=0, examples=[70.35])
    TotalCharges: float = Field(ge=0, examples=[844.20])


class PredictionResponse(BaseModel):
    """Response schema for a single prediction."""

    churn_prediction: int = Field(description="0 = No Churn, 1 = Churn")
    churn_probability: float = Field(description="Probability of churn (0-1)")
    risk_level: str = Field(description="low / medium / high")


class BatchRequest(BaseModel):
    """Request schema for batch predictions."""

    customers: list[CustomerInput]


class BatchResponse(BaseModel):
    """Response schema for batch predictions."""

    predictions: list[PredictionResponse]
    total: int
    churn_count: int


class HealthResponse(BaseModel):
    """Response schema for health check."""

    status: str
    model_loaded: bool
    version: str
