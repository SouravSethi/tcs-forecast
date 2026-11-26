from app.tools.document_sources import download_recent_transcripts


class FakeResponse:
    def __init__(self, text="", content=b"", url="https://www.bseindia.com/transcript.pdf"):
        self.text = text
        self.content = content
        self.url = url

    def raise_for_status(self):
        return None

    def iter_content(self, chunk_size):
        yield self.content


def test_discovers_and_downloads_only_the_two_latest_transcripts(monkeypatch, tmp_path):
    html = """
    <div class="documents concalls">
      <ul>
        <li><div class="ink-600">Oct 2026</div>
          <a title="Raw Transcript" href="https://www.bseindia.com/oct.pdf">Transcript</a>
        </li>
        <li><div class="ink-600">Jul 2026</div>
          <a title="Raw Transcript" href="https://www.bseindia.com/jul.pdf">Transcript</a>
        </li>
        <li><div class="ink-600">Apr 2026</div>
          <a title="Raw Transcript" href="https://www.bseindia.com/apr.pdf">Transcript</a>
        </li>
      </ul>
    </div>
    """
    calls = []

    def fake_get(url, **kwargs):
        calls.append(url)
        if "consolidated/" in url:
            return FakeResponse(text=html)
        return FakeResponse(content=b"%PDF-1.7 fake")

    monkeypatch.setattr("app.tools.document_sources.requests.get", fake_get)

    result = download_recent_transcripts(
        "https://www.screener.in/company/TCS/consolidated/#documents",
        tmp_path,
    )

    assert [item["period"] for item in result] == ["Oct 2026", "Jul 2026"]
    assert sorted(path.name for path in tmp_path.glob("*.pdf")) == [
        "tcs_transcript_202607.pdf",
        "tcs_transcript_202610.pdf",
    ]
    assert calls[-2:] == [
        "https://www.bseindia.com/oct.pdf",
        "https://www.bseindia.com/jul.pdf",
    ]
