"""Create a submission ZIP with explicit inclusion rules and content hashes."""
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib
import json
import zipfile

ROOT=Path(__file__).resolve().parents[1]

def safe_to_package(p):
    return p.is_file() and "__pycache__" not in p.parts and p.name not in {"submission_manifest.json", "secrets.toml"} and not p.name.startswith(".env") and p.suffix.lower() not in {".pem", ".key"}

def main():
    files=[]
    for folder in ["src","scripts","tests","data","models","reports","docs",".streamlit"]:
        files.extend(p for p in (ROOT/folder).rglob("*") if safe_to_package(p))
    files.extend(ROOT/name for name in ["app.py","README.md","requirements.txt","requirements-lock.txt","start.bat","setup.bat",".gitignore"])
    files.extend(ROOT.glob("*.pdf"))
    files.append(ROOT/"output/HeartScope_项目汇报.pptx")
    for p in files:
        if not p.exists():raise FileNotFoundError(p)
    manifest={"created_at":datetime.now(ZoneInfo("Asia/Shanghai")).isoformat(),
        "files":{p.relative_to(ROOT).as_posix():{"bytes":p.stat().st_size,"sha256":hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(files)}}
    mp=ROOT/"reports/submission_manifest.json"
    mp.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    files.append(mp)
    destination=ROOT/"output/HeartScope_完整提交包.zip"
    with zipfile.ZipFile(destination,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=8) as z:
        for p in sorted(files):z.write(p,"HeartScope/"+p.relative_to(ROOT).as_posix())
    with zipfile.ZipFile(destination) as z:
        assert z.testzip() is None
        for rel,meta in manifest["files"].items():
            assert hashlib.sha256(z.read("HeartScope/"+rel)).hexdigest()==meta["sha256"]
    print(f"Verified {len(files)} files. ZIP size: {destination.stat().st_size:,} bytes.")

if __name__=="__main__":main()
