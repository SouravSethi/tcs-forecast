from datetime import datetime, timezone
from typing import Any

from sqlalchemy import DateTime, Integer, JSON, String, Text, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column
from sqlalchemy.pool import StaticPool


class Base(DeclarativeBase):
    pass


class ForecastLog(Base):
    __tablename__ = "forecast_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    request_id: Mapped[str] = mapped_column(String(36), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    request_json: Mapped[dict[str, Any]] = mapped_column(JSON)
    response_json: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)


class Database:
    def __init__(self, url: str) -> None:
        options: dict[str, Any] = {"pool_pre_ping": True}
        if url.startswith("sqlite") and ":memory:" in url:
            options.update(
                connect_args={"check_same_thread": False},
                poolclass=StaticPool,
            )
        self.engine = create_engine(url, **options)

    def create_schema(self) -> None:
        Base.metadata.create_all(self.engine)

    def log(
        self,
        request_id: str,
        request_data: dict[str, Any],
        response_data: dict[str, Any] | None,
        error_message: str | None = None,
    ) -> None:
        with Session(self.engine) as session:
            session.add(
                ForecastLog(
                    request_id=request_id,
                    request_json=request_data,
                    response_json=response_data,
                    error_message=error_message,
                )
            )
            session.commit()
