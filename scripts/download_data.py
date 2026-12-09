"""Acquire the original public UCI archive and record its provenance."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib
import io
import json
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
URL = "https://archive.ics.uci.edu/static/public/45/heart+disease.zip"

def main():
    folder = ROOT / "data/raw"
    folder.mkdir(parents=True, exist_ok=True)
    archive = folder / "heart_disease_uci.zip"
    if not archive.exists():
        request = urllib.request.Request(URL, headers={"User-Agent": "HeartScope-course-project/1.0"})
        with urllib.request.urlopen(request, timeout=90) as response:
            content = response.read()
        # Check before keeping a response body (e.g. an HTML error page).
        with zipfile.ZipFile(io.BytesIO(content)) as z:
            z.getinfo("processed.cleveland.data")
        archive.write_bytes(content)
    with zipfile.ZipFile(archive) as z:
        for name in ("processed.cleveland.data", "heart-disease.names"):
            (folder / name).write_bytes(z.read(name))
    manifest_path = ROOT / "data/source_manifest.json"
    previous = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    manifest = {
        "dataset": "UCI Heart Disease / processed Cleveland subset",
        "landing_page": "https://archive.ics.uci.edu/dataset/45/heart+disease",
        "doi": "https://doi.org/10.24432/C52P4X",
        "download_url": URL,
        "accessed_at": previous.get("accessed_at", datetime.now(ZoneInfo("Asia/Shanghai")).isoformat()),
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "creators": ["Andras Janosi", "William Steinbrunn", "Matthias Pfisterer", "Robert Detrano"],
        "selected_file": "processed.cleveland.data",
        "files": {p.name: {"bytes": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in folder.iterdir() if p.is_file()},
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Original data and SHA-256 manifest ready.")

if __name__ == "__main__":
    main()
