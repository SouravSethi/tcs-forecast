from datetime import datetime, timezone

from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.agent import ForecastRateLimitError
from app.config import Settings
from app.database import Database, ForecastLog
from app.main import create_app
from app.schemas import (
    Confidence,
    Direction,
    Finding,
    FinancialMetric,
    ForecastNarrative,
    ForecastResponse,
    ManagementTheme,
    SourceDocument,
)


class FakeAgent:
    def generate(self, request):
        return ForecastResponse(
            request_id="test-request-id",
            generated_at=datetime.now(timezone.utc),
            company=request.company,
            horizon_quarters=request.horizon_quarters,
            narrative=ForecastNarrative(
                outlook="Steady outlook with demand uncertainty.",
                revenue_direction=Direction.stable,
                margin_direction=Direction.stable,
                confidence=Confidence.medium,
                drivers=[
                    Finding(
                        assessment="AI services may support demand.",
                        rationale="Management described AI-related opportunity.",
                        source_ids=["q2_fy27_transcript:p3"],
                    )
                ],
                risks=[
                    Finding(
                        assessment="Client spending remains uncertain.",
                        rationale="Management noted a cautious demand environment.",
                        source_ids=["q1_fy27_transcript:p2"],
                    )
                ],
                management_themes=[
                    ManagementTheme(
                        theme="AI",
                        sentiment="constructive",
                        forward_looking_statement="Opportunity pipeline is developing.",
                        source_ids=["q2_fy27_transcript:p3"],
                    )
                ],
                limitations=["The forecast is qualitative and not investment advice."],
            ),
            financial_snapshot=[
                FinancialMetric(
                    period="Sep 2026",
                    revenue_crore=73188,
                    net_profit_crore=13934,
                    operating_profit_crore=18815,
                    operating_margin_percent=26,
                )
            ],
            source_documents=[
                SourceDocument(
                    source_id="financial-data",
                    title="Quarterly results",
                    url="https://example.test",
                    document_type="quarterly_financial_results",
                )
            ],
        )


class RateLimitedAgent:
    def generate(self, request):
        raise ForecastRateLimitError(
            "Groq rate limit reached. Retry after 10 seconds.",
            retry_after="10",
        )


def test_forecast_endpoint_logs_request_and_final_json():
    database = Database("sqlite:///:memory:")
    application = create_app(Settings(database_url="sqlite:///:memory:"), database, FakeAgent())

    with TestClient(application) as client:
        response = client.post(
            "/forecast",
            json={"analysis_question": "Assess TCS revenue and margin outlook."},
        )

    assert response.status_code == 200
    assert response.json()["financial_snapshot"][0]["revenue_crore"] == 73188
    with Session(database.engine) as session:
        entry = session.query(ForecastLog).one()
        assert entry.request_json["company"] == "TCS"
        assert entry.response_json["narrative"]["revenue_direction"] == "stable"
        assert entry.error_message is None


def test_groq_rate_limit_returns_retryable_503_and_is_logged():
    database = Database("sqlite:///:memory:")
    application = create_app(
        Settings(database_url="sqlite:///:memory:"),
        database,
        RateLimitedAgent(),
    )

    with TestClient(application) as client:
        response = client.post(
            "/forecast",
            json={"analysis_question": "Assess TCS revenue and margin outlook."},
        )

    assert response.status_code == 503
    assert response.headers["retry-after"] == "10"
    assert "Groq rate limit reached" in response.json()["detail"]
    with Session(database.engine) as session:
        entry = session.query(ForecastLog).one()
        assert entry.response_json is None
        assert entry.error_message == "Groq rate limit reached. Retry after 10 seconds."


def test_invalid_forecast_request_is_logged():
    database = Database("sqlite:///:memory:")
    application = create_app(Settings(database_url="sqlite:///:memory:"), database, FakeAgent())

    with TestClient(application) as client:
        response = client.post(
            "/forecast",
            json={"company": "IBM", "analysis_question": "Assess business outlook."},
        )

    assert response.status_code == 422
    with Session(database.engine) as session:
        entry = session.query(ForecastLog).one()
        assert entry.request_json["payload"]["company"] == "IBM"
        assert entry.response_json["detail"][0]["type"] == "string_pattern_mismatch"
        assert entry.error_message == "Forecast request validation failed."
