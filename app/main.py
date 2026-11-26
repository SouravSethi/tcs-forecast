from contextlib import asynccontextmanager
import logging
from typing import Any
from uuid import uuid4

from fastapi import FastAPI, HTTPException, Request
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from app.agent import ForecastAgent, ForecastError, ForecastRateLimitError
from app.config import Settings, settings
from app.database import Database
from app.schemas import ForecastRequest, ForecastResponse
from app.tools.financial_data import FinancialDataError
from app.tools.qualitative_analysis import QualitativeAnalysisError


logger = logging.getLogger(__name__)


def create_app(
    app_settings: Settings | None = None,
    database: Database | None = None,
    agent: Any | None = None,
) -> FastAPI:
    config = app_settings or settings
    db = database or Database(config.database_url)
    forecast_agent = agent or ForecastAgent(config)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        db.create_schema()
        yield

    application = FastAPI(
        title="TCS Financial Forecasting Agent",
        version="1.0.0",
        description="A document-grounded qualitative business outlook for TCS.",
        lifespan=lifespan,
    )

    @application.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @application.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError) -> JSONResponse:
        errors = [
            {"loc": list(error["loc"]), "msg": error["msg"], "type": error["type"]}
            for error in exc.errors()
        ]
        if request.url.path == "/forecast":
            raw_request: Any = exc.body
            if not isinstance(raw_request, (dict, list, str, int, float, bool, type(None))):
                raw_request = repr(raw_request)
            request_id = str(uuid4())
            error_response = {"request_id": request_id, "detail": errors}
            db.log(
                request_id,
                {"payload": raw_request},
                error_response,
                "Forecast request validation failed.",
            )
        return JSONResponse(status_code=422, content=jsonable_encoder({"detail": errors}))

    @application.post("/forecast", response_model=ForecastResponse)
    def forecast(payload: ForecastRequest) -> ForecastResponse:
        request_id = str(uuid4())
        request_data = payload.model_dump(mode="json")
        try:
            result = forecast_agent.generate(payload)
            response_data = result.model_dump(mode="json")
            db.log(result.request_id, request_data, response_data)
            return result
        except (ForecastError, FinancialDataError, QualitativeAnalysisError) as exc:
            db.log(request_id, request_data, None, str(exc))
            headers = (
                {"Retry-After": exc.retry_after}
                if isinstance(exc, ForecastRateLimitError) and exc.retry_after
                else None
            )
            raise HTTPException(status_code=503, detail=str(exc), headers=headers) from exc
        except Exception as exc:
            logger.exception("Unexpected error while generating TCS forecast")
            db.log(
                request_id,
                request_data,
                None,
                f"Unexpected {type(exc).__name__} while generating forecast.",
            )
            raise HTTPException(
                status_code=500,
                detail=f"Forecast generation failed ({type(exc).__name__}).",
            ) from exc

    return application


app = create_app()
