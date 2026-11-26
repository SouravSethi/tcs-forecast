from pathlib import Path

from app.config import settings
from app.tools.document_sources import download_recent_transcripts


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DESTINATION = PROJECT_ROOT / "data" / "raw"


def download() -> None:
    for document in download_recent_transcripts(settings.screener_url, DESTINATION, limit=2):
        print(f"Downloaded {document['filename']} ({document['period']})")


if __name__ == "__main__":
    download()
