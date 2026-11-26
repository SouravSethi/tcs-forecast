from datetime import date
from typing import Any

import requests
from bs4 import BeautifulSoup
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field


class FinancialQuery(BaseModel):
    periods: int = Field(default=2, ge=1, le=4)


class FinancialDataError(RuntimeError):
    pass


def _number(value: str) -> float | None:
    normalized = value.replace(",", "").replace("%", "").strip()
    if normalized in {"", "-", "--", "—"}:
        return None
    try:
        return float(normalized)
    except ValueError:
        return None


class FinancialDataExtractorTool:
    """Fetch and normalize the latest consolidated quarterly figures from Screener."""

    def __init__(self, url: str) -> None:
        self.url = url
        self.tool = StructuredTool.from_function(
            func=self.extract,
            name="financial_data_extractor",
            description=(
                "Fetches TCS consolidated quarterly results and extracts revenue, net profit, "
                "operating profit and operating margin for the latest quarters."
            ),
            args_schema=FinancialQuery,
        )

    def extract(self, periods: int = 2) -> dict[str, Any]:
        try:
            response = requests.get(
                self.url,
                headers={"User-Agent": "TCS-Forecast-Demo/1.0 (financial research)"},
                timeout=20,
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            raise FinancialDataError(f"Unable to retrieve financial data from {self.url}: {exc}") from exc

        soup = BeautifulSoup(response.text, "html.parser")
        section = soup.select_one("#quarters [data-result-table] table")
        if section is None:
            raise FinancialDataError("Quarterly results table was not found in the source page.")

        headers = section.select("thead th[data-date-key]")
        dates = [header.get("data-date-key", "") for header in headers]
        selected = sorted(
            [(index, value) for index, value in enumerate(dates) if value],
            key=lambda item: item[1],
        )[-periods:]
        if not selected:
            raise FinancialDataError("Quarterly result dates were not present in the source table.")

        row_aliases = {
            "sales": "revenue_crore",
            "net profit": "net_profit_crore",
            "operating profit": "operating_profit_crore",
            "opm %": "operating_margin_percent",
        }
        extracted: dict[str, dict[str, Any]] = {}
        for row in section.select("tbody tr"):
            label_cell = row.select_one("td.text")
            if label_cell is None:
                continue
            label = (
                " ".join(label_cell.get_text(" ", strip=True).lower().split())
                .replace("+", "")
                .strip()
            )
            target = row_aliases.get(label)
            if target is None:
                continue
            cells = row.find_all("td", recursive=False)[1:]
            for index, period in selected:
                if index >= len(cells):
                    continue
                extracted.setdefault(period, {"period": period})[target] = _number(
                    cells[index].get_text(" ", strip=True)
                )

        metrics = [extracted[period] for _, period in selected if period in extracted]
        required = {"revenue_crore", "net_profit_crore", "operating_profit_crore", "operating_margin_percent"}
        if len(metrics) != len(selected) or any(
            not required.issubset(item) or any(item[key] is None for key in required)
            for item in metrics
        ):
            raise FinancialDataError("The source table is missing one or more required quarterly metrics.")

        for item in metrics:
            item["period"] = date.fromisoformat(item["period"]).strftime("%b %Y")
        return {
            "source": self.url,
            "currency_unit": "INR crore",
            "metrics": metrics,
        }
