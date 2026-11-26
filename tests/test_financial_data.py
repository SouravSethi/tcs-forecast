from app.tools.financial_data import FinancialDataExtractorTool


def test_extracts_latest_two_quarters_and_normalizes_numbers(monkeypatch):
    html = """
    <section id="quarters"><div data-result-table><table>
      <thead><tr>
        <th data-date-key="2026-03-31">Mar 2026</th>
        <th data-date-key="2026-06-30">Jun 2026</th>
        <th data-date-key="2026-09-30">Sep 2026</th>
      </tr></thead>
      <tbody>
        <tr><td class="text"><button>Sales <span>+</span></button></td><td>70,698</td><td>72,275</td><td>73,188</td></tr>
        <tr><td class="text">Operating Profit</td><td>19,276</td><td>18,556</td><td>18,815</td></tr>
        <tr><td class="text">OPM %</td><td>27%</td><td>26%</td><td>26%</td></tr>
        <tr><td class="text">Net Profit</td><td>13,784</td><td>13,420</td><td>13,934</td></tr>
      </tbody>
    </table></div></section>
    """

    class Response:
        text = html

        @staticmethod
        def raise_for_status():
            return None

    monkeypatch.setattr("app.tools.financial_data.requests.get", lambda *args, **kwargs: Response())
    result = FinancialDataExtractorTool("https://example.test/results").extract(periods=2)

    assert result["metrics"] == [
        {
            "period": "Jun 2026",
            "revenue_crore": 72275.0,
            "net_profit_crore": 13420.0,
            "operating_profit_crore": 18556.0,
            "operating_margin_percent": 26.0,
        },
        {
            "period": "Sep 2026",
            "revenue_crore": 73188.0,
            "net_profit_crore": 13934.0,
            "operating_profit_crore": 18815.0,
            "operating_margin_percent": 26.0,
        },
    ]
