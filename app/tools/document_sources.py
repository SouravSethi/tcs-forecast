from datetime import datetime
from pathlib import Path
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup


ALLOWED_DOCUMENT_HOSTS = {"www.bseindia.com", "www.tcs.com", "tcs.com"}
MAX_PDF_BYTES = 30 * 1024 * 1024
REQUEST_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
    ),
}


class DocumentSourceError(RuntimeError):
    pass


def _safe_pdf_url(url: str) -> bool:
    parsed = urlparse(url)
    return parsed.scheme == "https" and parsed.hostname in ALLOWED_DOCUMENT_HOSTS


def download_recent_transcripts(
    index_url: str,
    destination: Path,
    limit: int = 2,
) -> list[dict[str, str]]:
    try:
        page = requests.get(
            index_url,
            headers={**REQUEST_HEADERS, "Accept": "text/html,application/xhtml+xml"},
            timeout=20,
        )
        page.raise_for_status()
    except requests.RequestException as exc:
        raise DocumentSourceError(f"Unable to discover TCS transcripts: {exc}") from exc

    soup = BeautifulSoup(page.text, "html.parser")
    documents: list[tuple[datetime, str, str]] = []
    for item in soup.select(".documents.concalls li"):
        label = item.select_one("div.ink-600")
        link = item.find("a", title="Raw Transcript")
        if label is None or link is None:
            continue
        try:
            period = datetime.strptime(label.get_text(" ", strip=True), "%b %Y")
        except ValueError:
            continue
        url = str(link.get("href", ""))
        if _safe_pdf_url(url):
            documents.append((period, label.get_text(" ", strip=True), url))

    documents.sort(key=lambda item: item[0], reverse=True)
    if len(documents) < limit:
        raise DocumentSourceError(
            f"Found only {len(documents)} downloadable transcript(s); expected {limit}."
        )

    destination.mkdir(parents=True, exist_ok=True)
    downloaded: list[dict[str, str]] = []
    for period, label, url in documents[:limit]:
        filename = f"tcs_transcript_{period:%Y%m}.pdf"
        target = destination / filename
        try:
            response = requests.get(
                url,
                headers={
                    **REQUEST_HEADERS,
                    "Accept": "application/pdf,*/*",
                    "Referer": index_url,
                },
                timeout=30,
                stream=True,
            )
            response.raise_for_status()
            final_url = response.url
            if not _safe_pdf_url(final_url):
                raise DocumentSourceError(f"Unexpected transcript redirect host for {url}")
            content = bytearray()
            for chunk in response.iter_content(chunk_size=64 * 1024):
                content.extend(chunk)
                if len(content) > MAX_PDF_BYTES:
                    raise DocumentSourceError(f"Transcript PDF exceeded size limit: {url}")
            if not content.startswith(b"%PDF-"):
                raise DocumentSourceError(f"Transcript source did not return a PDF: {url}")
        except requests.RequestException as exc:
            raise DocumentSourceError(f"Unable to download transcript {url}: {exc}") from exc
        target.write_bytes(content)
        downloaded.append(
            {
                "filename": filename,
                "period": label,
                "url": url,
            }
        )
    return downloaded
