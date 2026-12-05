"""Pydantic request/response schemas for the online API.

Design choices:
  * Core signals (age, credit limit, transaction count/amount) are REQUIRED.
  * Other numeric fields are optional -> imputed with train medians.
  * Numeric bounds are generous but reject physically impossible values
    (negatives, NaN/inf, absurd magnitudes) with HTTP 422.
  * Categoricals accept ANY short string: unseen categories are not an error,
    the encoder ignores them and the response carries a warning.
  * Unknown fields are rejected (extra="forbid") to catch typos / bad payloads.
"""
from typing import List, Optional

from pydantic import BaseModel, ConfigDict, Field


class CustomerFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    clientnum: Optional[str] = Field(default=None, max_length=64, description="Caller's record id (echoed back)")
    customer_age: float = Field(..., ge=16, le=120)
    total_trans_ct: float = Field(..., ge=0, le=1000, description="Transactions in last 12 months")
    total_trans_amt: float = Field(..., ge=0, le=1_000_000)
    credit_limit: float = Field(..., ge=0, le=1_000_000)

    dependent_count: Optional[float] = Field(default=None, ge=0, le=30)
    months_on_book: Optional[float] = Field(default=None, ge=0, le=720)
    total_relationship_count: Optional[float] = Field(default=None, ge=0, le=50)
    months_inactive_12_mon: Optional[float] = Field(default=None, ge=0, le=12)
    contacts_count_12_mon: Optional[float] = Field(default=None, ge=0, le=365)
    total_revolving_bal: Optional[float] = Field(default=None, ge=0, le=1_000_000)
    avg_open_to_buy: Optional[float] = Field(default=None, ge=0, le=1_000_000)
    total_amt_chng_q4_q1: Optional[float] = Field(default=None, ge=0, le=100)
    total_ct_chng_q4_q1: Optional[float] = Field(default=None, ge=0, le=100)
    avg_utilization_ratio: Optional[float] = Field(default=None, ge=0, le=5)

    gender: Optional[str] = Field(default=None, max_length=64)
    education_level: Optional[str] = Field(default=None, max_length=64)
    marital_status: Optional[str] = Field(default=None, max_length=64)
    income_category: Optional[str] = Field(default=None, max_length=64)
    card_category: Optional[str] = Field(default=None, max_length=64)


class PredictionResponse(BaseModel):
    clientnum: Optional[str] = None
    churn_score: float = Field(..., description="Model score in [0,1]; class-weighted, NOT a calibrated probability")
    churn_flag: bool
    threshold: float
    fallback_used: bool
    model_version: str
    warnings: List[str] = []


class BatchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    records: List[CustomerFeatures] = Field(..., min_length=1, max_length=1000)


class BatchResponse(BaseModel):
    predictions: List[PredictionResponse]


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_version: str
