from datetime import datetime
from enum import Enum

from pydantic import BaseModel, Field


class ForecastRequest(BaseModel):
    company: str = Field(default="TCS", pattern="^TCS$")
    horizon_quarters: int = Field(default=2, ge=1, le=4)
    analysis_question: str = Field(
        default="Assess the business outlook, growth drivers, and key risks.",
        min_length=10,
        max_length=1000,
    )


class Direction(str, Enum):
    improving = "improving"
    stable = "stable"
    weakening = "weakening"
    uncertain = "uncertain"


class Confidence(str, Enum):
    low = "low"
    medium = "medium"
    high = "high"


class Finding(BaseModel):
    assessment: str = Field(max_length=400)
    rationale: str = Field(max_length=500)
    source_ids: list[str] = Field(min_length=1)


class ManagementTheme(BaseModel):
    theme: str = Field(max_length=160)
    sentiment: str = Field(max_length=80)
    forward_looking_statement: str = Field(max_length=400)
    source_ids: list[str] = Field(min_length=1)


class ForecastNarrative(BaseModel):
    outlook: str = Field(max_length=1200)
    revenue_direction: Direction
    margin_direction: Direction
    confidence: Confidence
    drivers: list[Finding] = Field(min_length=1, max_length=4)
    risks: list[Finding] = Field(min_length=1, max_length=4)
    management_themes: list[ManagementTheme] = Field(min_length=1, max_length=4)
    limitations: list[str] = Field(min_length=1, max_length=4)


class FinancialMetric(BaseModel):
    period: str
    revenue_crore: float | None = None
    net_profit_crore: float | None = None
    operating_profit_crore: float | None = None
    operating_margin_percent: float | None = None


class SourceDocument(BaseModel):
    source_id: str
    title: str
    url: str
    document_type: str


class ForecastResponse(BaseModel):
    request_id: str
    generated_at: datetime
    company: str
    horizon_quarters: int
    narrative: ForecastNarrative
    financial_snapshot: list[FinancialMetric]
    source_documents: list[SourceDocument]
