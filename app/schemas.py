from datetime import datetime

from pydantic import BaseModel, Field


class ClassifyRequest(BaseModel):
    description: str = Field(min_length=2)
    merchant: str = Field(min_length=2)


class ClassifyResponse(BaseModel):
    category: str


class ExpenseCreateRequest(BaseModel):
    description: str = Field(min_length=2)
    merchant: str = Field(min_length=2)
    amount: float = Field(gt=0)


class ExpenseResponse(BaseModel):
    id: int
    created_at: datetime
    description: str
    merchant: str
    amount: float
    predicted_category: str

    model_config = {"from_attributes": True}
