import json
from types import SimpleNamespace

import httpx
import pytest
from groq import APIStatusError, BadRequestError

from app.agent import (
    ForecastAgent,
    ForecastError,
    ForecastNarrativeOutput,
    GroundingReview,
    HistoricalCitationError,
)
from app.config import Settings
from app.schemas import (
    Confidence,
    Direction,
    Finding,
    ForecastNarrative,
    ForecastRequest,
    ManagementTheme,
)


def test_groq_structured_models_use_json_mode_and_local_schema(monkeypatch, tmp_path):
    agent = ForecastAgent(
        Settings(
            groq_api_key="test-key",
            transcript_dir=tmp_path,
            embedding_cache_dir=tmp_path / "models",
        )
    )
    model_options = []
    schema_options = []

    class FakeChatGroq:
        def __init__(self, **options):
            model_options.append(options)

        def with_structured_output(self, schema, **options):
            schema_options.append((schema, options))
            return SimpleNamespace(schema=schema)

    monkeypatch.setattr("app.agent.ChatGroq", FakeChatGroq)

    agent._structured_model()
    agent._grounding_model()

    assert [schema for schema, _ in schema_options] == [
        ForecastNarrativeOutput,
        GroundingReview,
    ]
    assert all(
        options == {"method": "json_mode"}
        for _, options in schema_options
    )
    assert [options["max_tokens"] for options in model_options] == [3000, 800]
    assert all(options["reasoning_effort"] == "low" for options in model_options)


def test_single_string_limitations_are_normalized_to_a_list():
    output = ForecastNarrativeOutput(
        outlook="Demand is steady.",
        revenue_direction=Direction.stable,
        margin_direction=Direction.stable,
        confidence=Confidence.medium,
        drivers=[
            {
                "assessment": "Demand remains steady.",
                "rationale": "Recent evidence describes stable demand.",
                "source_ids": ["recent_call:p1"],
            }
        ],
        risks=[
            {
                "assessment": "Demand could weaken.",
                "rationale": "The outlook remains uncertain.",
                "source_ids": ["recent_call:p1"],
            }
        ],
        management_themes=[
            {
                "theme": "Demand",
                "sentiment": "steady",
                "forward_looking_statement": "Management expects stable demand.",
                "source_ids": ["recent_call:p1"],
            }
        ],
        limitations="Only one current transcript was available.",
    )

    narrative = ForecastAgent._validate_narrative_output(output)

    assert narrative.limitations == ["Only one current transcript was available."]


def test_unsupported_outlook_uses_uncertain_fallback():
    narrative = ForecastNarrative(
        outlook="Revenue should accelerate next quarter.",
        revenue_direction=Direction.improving,
        margin_direction=Direction.stable,
        confidence=Confidence.medium,
        drivers=[
            Finding(
                assessment="Demand is steady.",
                rationale="The call describes stable demand.",
                source_ids=["recent_call:p1"],
            )
        ],
        risks=[
            Finding(
                assessment="Demand could weaken.",
                rationale="The outlook remains uncertain.",
                source_ids=["recent_call:p1"],
            )
        ],
        management_themes=[
            ManagementTheme(
                theme="Demand",
                sentiment="steady",
                forward_looking_statement="Management expects stable demand.",
                source_ids=["recent_call:p1"],
            )
        ],
        limitations=["Only one transcript was retrieved."],
    )

    fallback = ForecastAgent._remove_unsupported_findings(
        narrative,
        [{"finding_id": "outlook", "reason": "The excerpt does not support acceleration."}],
    )

    assert fallback.revenue_direction == Direction.uncertain
    assert fallback.margin_direction == Direction.uncertain
    assert fallback.confidence == Confidence.low
    assert "does not support a reliable directional forecast" in fallback.outlook
    assert any("generated outlook was not supported" in item for item in fallback.limitations)


@pytest.mark.parametrize("retry_omits_finding", [False, True])
def test_grounding_review_retries_only_missing_finding_ids(
    monkeypatch,
    tmp_path,
    retry_omits_finding,
):
    agent = ForecastAgent(
        Settings(
            transcript_dir=tmp_path,
            embedding_cache_dir=tmp_path / "models",
        )
    )
    narrative = ForecastNarrative(
        outlook="Demand appears stable.",
        revenue_direction=Direction.stable,
        margin_direction=Direction.stable,
        confidence=Confidence.medium,
        drivers=[
            Finding(
                assessment="Demand is steady.",
                rationale="The call describes stable demand.",
                source_ids=["recent_call:p1"],
            )
        ],
        risks=[
            Finding(
                assessment="Demand could weaken.",
                rationale="The outlook remains uncertain.",
                source_ids=["recent_call:p1"],
            )
        ],
        management_themes=[
            ManagementTheme(
                theme="Demand",
                sentiment="steady",
                forward_looking_statement="Management expects stable demand.",
                source_ids=["recent_call:p1"],
            )
        ],
        limitations=["Only one transcript was retrieved."],
    )
    financial = {
        "metrics": [{"period": "Sep 2026", "operating_margin_percent": 26}]
    }
    passages = [
        {
            "source_id": "recent_call:p1",
            "title": "Oct 2026",
            "temporal_status": "current_or_post_reporting",
            "excerpt": "Management describes stable demand.",
        }
    ]
    review_calls = []

    def invoke_fake_review(messages):
        human_message = messages.to_messages()[1]
        audit_data = json.loads(
            human_message.content.split("Claims and evidence_by_id JSON:\n", 1)[1]
        )
        claims = audit_data["claims"]
        review_calls.append([item["finding_id"] for item in claims])
        omitted_id = "limitation:0"
        if len(review_calls) == 1:
            claims = [item for item in claims if item["finding_id"] != omitted_id]
        elif retry_omits_finding:
            claims = []
        return SimpleNamespace(
            findings=[
                SimpleNamespace(
                    finding_id=item["finding_id"],
                    supported=item["finding_id"] != omitted_id,
                    reason="Limitation not supported by the available source."
                    if item["finding_id"] == omitted_id
                    else "Supported.",
                )
                for item in claims
            ]
        )

    monkeypatch.setattr(
        agent,
        "_grounding_model",
        lambda: SimpleNamespace(invoke=invoke_fake_review),
    )

    unsupported = agent._review_grounding(narrative, financial, passages)

    assert review_calls[1] == ["limitation:0"]
    assert unsupported == [
        {
            "finding_id": "limitation:0",
            "reason": (
                "Grounding review did not return exactly one result after a "
                "targeted retry; treated as unsupported."
                if retry_omits_finding
                else "Limitation not supported by the available source."
            ),
        }
    ]


def test_truncated_groq_structured_output_becomes_forecast_error():
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    response = httpx.Response(400, request=request)
    provider_error = BadRequestError(
        "Failed to parse tool call arguments as JSON",
        response=response,
        body={
            "error": {
                "code": "tool_use_failed",
                "message": "Failed to parse tool call arguments as JSON",
            }
        },
    )

    def fail_invoke(_):
        raise provider_error

    with pytest.raises(ForecastError, match="tool_use_failed"):
        ForecastAgent._invoke_model(SimpleNamespace(invoke=fail_invoke), [])


def test_groq_api_status_errors_are_reported_with_provider_status():
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    response = httpx.Response(503, request=request)
    provider_error = APIStatusError(
        "provider unavailable",
        response=response,
        body={
            "error": {
                "code": "service_unavailable",
                "message": "Provider is temporarily unavailable.",
            }
        },
    )

    def fail_invoke(_):
        raise provider_error

    with pytest.raises(
        ForecastError,
        match=r"HTTP 503, service_unavailable.*temporarily unavailable",
    ):
        ForecastAgent._invoke_model(SimpleNamespace(invoke=fail_invoke), [])


def test_langgraph_runs_forecast_nodes_in_order(monkeypatch, tmp_path):
    agent = ForecastAgent(
        Settings(
            transcript_dir=tmp_path,
            embedding_cache_dir=tmp_path / "models",
        )
    )
    operations = []
    captured_evidence = {}
    financial_data = {
        "source": "https://example.test/financial-results",
        "metrics": [
            {
                "period": "Sep 2026",
                "revenue_crore": 73188,
                "net_profit_crore": 13934,
                "operating_profit_crore": 18815,
                "operating_margin_percent": 26,
            }
        ],
    }
    qualitative_data = {
        "passages": [
            {
                "source_id": "q2_fy27_transcript:p3",
                "title": "Oct 2026",
                "url": "https://example.test/transcript.pdf",
                "excerpt": (
                    "Management discussed demand for AI services. "
                    "Our operating margins remained stable sequentially at 24%."
                ),
            },
            {
                "source_id": "q1_fy27_transcript:p12",
                "title": "Jul 2026",
                "url": "https://example.test/older-transcript.pdf",
                "excerpt": "Management expected demand improvement in Q2.",
            },
            {
                "source_id": "q2_fy27_transcript:p24",
                "title": "Oct 2026",
                "url": "https://example.test/transcript.pdf",
                "excerpt": (
                    "Management expects capacity creation to reflect in revenue and "
                    "notes incremental headwinds."
                ),
            },
        ]
    }
    agent.financial_tool = SimpleNamespace(
        tool=SimpleNamespace(
            invoke=lambda args: (operations.append("financial"), financial_data)[1]
        )
    )
    agent.qualitative_tool = SimpleNamespace(
        tool=SimpleNamespace(
            invoke=lambda args: (operations.append("qualitative"), qualitative_data)[1]
        )
    )
    narrative = ForecastNarrative(
        outlook="Demand trends appear stable.",
        revenue_direction=Direction.stable,
        margin_direction=Direction.stable,
        confidence=Confidence.medium,
        drivers=[
            Finding(
                assessment="AI services may support growth.",
                rationale="Management discussed AI demand.",
                source_ids=["q2_fy27_transcript:p3"],
            )
        ],
        risks=[
            Finding(
                assessment="Demand could remain uneven.",
                rationale="The provided evidence is limited.",
                source_ids=["q2_fy27_transcript:p3"],
            )
        ],
        management_themes=[
            ManagementTheme(
                theme="AI demand",
                sentiment="constructive",
                forward_looking_statement="Management expects continued interest.",
                source_ids=["q2_fy27_transcript:p3"],
            )
        ],
        limitations=["Only recent transcripts were analyzed."],
    )
    unsupported_narrative = narrative.model_copy(
        update={
            "drivers": [
                Finding(
                    assessment="Pent-up backlog should drive demand next quarter.",
                    rationale="The backlog is expected to improve demand.",
                    source_ids=["q2_fy27_transcript:p3"],
                )
            ]
        }
    )
    still_unsupported_narrative = narrative.model_copy(
        update={
            "drivers": [
                Finding(
                    assessment="AI-related hiring may drive growth.",
                    rationale="Management discussed hiring to support growth.",
                    source_ids=["q2_fy27_transcript:p3"],
                )
            ]
        }
    )
    final_unsupported_narrative = narrative.model_copy(
        update={
            "risks": [
                *narrative.risks,
                Finding(
                    assessment="Seasonality may pressure quarterly margins.",
                    rationale="The call identifies seasonality as a headwind.",
                    source_ids=["q2_fy27_transcript:p24"],
                ),
                Finding(
                    assessment="Margin compression is expected from the mix change.",
                    rationale="The call discussed mix change and incremental headwinds.",
                    source_ids=["q2_fy27_transcript:p24"],
                ),
            ]
        }
    )
    stale_narrative = narrative.model_copy(
        update={
            "drivers": [
                Finding(
                    assessment="Demand should rebound next quarter.",
                    rationale="A prior call expected improvement in Q2.",
                    source_ids=["q1_fy27_transcript:p12"],
                )
            ]
        }
    )
    stale_risk_narrative = narrative.model_copy(
        update={
            "drivers": narrative.drivers,
            "risks": [
                Finding(
                    assessment="Geopolitical uncertainty continues to affect demand.",
                    rationale="A prior call described conflicts affecting sentiment.",
                    source_ids=["q1_fy27_transcript:p12"],
                )
            ],
        }
    )
    model_calls = []
    review_calls = []

    def invoke_fake_model(messages):
        operations.append("synthesize")
        model_calls.append(messages)
        if len(model_calls) == 1:
            human_message = next(
                message
                for message in messages
                if "Evidence JSON:" in message.content
            )
            evidence_json = human_message.content.split("Evidence JSON:\n", 1)[1]
            captured_evidence.update(json.loads(evidence_json))
            return unsupported_narrative
        if len(model_calls) == 2:
            return still_unsupported_narrative
        return final_unsupported_narrative

    def invoke_fake_grounding_model(messages):
        operations.append("review")
        review_calls.append(messages)
        human_message = messages.to_messages()[1]
        audit_data = json.loads(
            human_message.content.split("Claims and evidence_by_id JSON:\n", 1)[1]
        )
        packet = audit_data["claims"]
        evidence_by_id = audit_data["evidence_by_id"]
        assert (
            json.dumps(audit_data).count(
                evidence_by_id["q2_fy27_transcript:p3"]["excerpt"]
            )
            == 1
        )
        assert any(item["finding_id"] == "outlook" for item in packet)
        assert any(item["finding_id"] == "limitation:0" for item in packet)
        assert all("cited_evidence" not in item for item in packet)
        driver = next(item for item in packet if item["finding_id"] == "driver:0")
        if len(review_calls) == 1:
            assert "backlog" in driver["claim"]["assessment"].lower()
            assert all(
                "backlog" not in evidence_by_id[source_id]["excerpt"].lower()
                for source_id in driver["evidence_scope"]
            )
        if len(review_calls) == 2:
            assert "ai-related hiring" in driver["claim"]["assessment"].lower()
            assert all(
                "ai-related hiring" not in evidence_by_id[source_id]["excerpt"].lower()
                for source_id in driver["evidence_scope"]
            )
        if len(review_calls) == 3:
            risk = next(item for item in packet if item["finding_id"] == "risk:2")
            assert "margin compression" in risk["claim"]["assessment"].lower()
            assert risk["evidence_scope"] == ["q2_fy27_transcript:p24"]
        unsupported_ids = (
            {"driver:0"}
            if len(review_calls) < 3
            else {"risk:2"}
        )
        reason = {
            1: "Cited excerpt does not support backlog.",
            2: "Cited excerpt does not support AI-related hiring.",
            3: "Excerpt does not state that margins will be compressed.",
        }[len(review_calls)]
        return SimpleNamespace(
            findings=[
                SimpleNamespace(
                    finding_id=item["finding_id"],
                    supported=item["finding_id"] not in unsupported_ids,
                    reason=reason
                    if item["finding_id"] in unsupported_ids
                    else "Supported by cited evidence.",
                )
                for item in packet
            ]
        )

    fake_model = SimpleNamespace(invoke=invoke_fake_model)
    monkeypatch.setattr(agent, "_structured_model", lambda: fake_model)
    monkeypatch.setattr(
        agent,
        "_grounding_model",
        lambda: SimpleNamespace(invoke=invoke_fake_grounding_model),
    )

    response = agent.generate(
        ForecastRequest(analysis_question="Assess TCS business outlook.")
    )

    assert set(operations[:2]) == {"financial", "qualitative"}
    assert operations[2:] == [
        "synthesize",
        "review",
        "synthesize",
        "review",
        "synthesize",
        "review",
    ]
    assert len(model_calls) == 3
    assert len(review_calls) == 3
    assert "unsupported claims" in model_calls[1][-1].content
    assert "do not merely paraphrase" in model_calls[1][-1].content.lower()
    assert "final correction attempt" in model_calls[2][-1].content.lower()
    assert response.narrative.outlook == "Demand trends appear stable."
    assert len(response.narrative.risks) == 2
    assert any("findings were omitted" in item for item in response.narrative.limitations)
    assert any(
        "OPM at 26%" in item and "operating margin at 24%" in item
        for item in response.narrative.limitations
    )
    assert all(
        "currency adjustment" not in item.lower()
        for item in response.narrative.limitations
    )
    assert response.source_documents[0].source_id == "financial-data"
    assert captured_evidence["latest_reported_financial_period"] == "Sep 2026"
    assert "OPM at 26%" in captured_evidence["margin_measurement_caveat"]
    assert captured_evidence["analysis_as_of_date"]
    passage_statuses = {
        passage["source_id"]: passage["temporal_status"]
        for passage in captured_evidence["qualitative_evidence"]
    }
    assert passage_statuses["q2_fy27_transcript:p3"] == "current_or_post_reporting"
    assert passage_statuses["q1_fy27_transcript:p12"] == "historical_context_only"
    with pytest.raises(HistoricalCitationError):
        agent._validate_citations(
            stale_narrative,
            {"q1_fy27_transcript:p12", "q2_fy27_transcript:p3"},
            {"q1_fy27_transcript:p12"},
        )
    with pytest.raises(HistoricalCitationError):
        agent._validate_citations(
            stale_risk_narrative,
            {"q1_fy27_transcript:p12", "q2_fy27_transcript:p3"},
            {"q1_fy27_transcript:p12"},
        )
