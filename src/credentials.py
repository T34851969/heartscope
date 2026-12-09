"""Read school credentials locally, never store them in artifacts or public defaults."""
import os
import re
from pathlib import Path
import tomllib
from src.data import ROOT

def read_key_file(path):
    raw = Path(path).read_bytes()
    for encoding in ("utf-8-sig", "utf-16", "gb18030"):
        try:
            key = raw.decode(encoding).strip()
        except UnicodeError:
            continue
        key = re.sub(r"^(?:api[ _-]*key|密钥)\s*[:：=]\s*", "", key, flags=re.IGNORECASE).strip()
        if key and key.isascii() and not any(c.isspace() for c in key) and not any(ord(c) < 32 for c in key):
            return key
    raise ValueError("密钥文件应只包含一行 API Key，编码为 UTF-8、UTF-16 或 GB18030。")

def school_credential():
    """Return only a credential and safe source label; exceptions never include paths."""
    if os.getenv("SCHOOL_API_KEY", "").strip():
        return os.environ["SCHOOL_API_KEY"].strip(), "学校环境变量"
    try:
        path = os.getenv("SCHOOL_API_KEY_FILE", "").strip()
        config = ROOT / ".streamlit/secrets.toml"
        if not path and config.exists():
            settings = tomllib.loads(config.read_text(encoding="utf-8-sig")).get("school_api", {})
            path = settings.get("key_file", "")
        if not path:
            return "", "未配置本地学校密钥"
        return read_key_file(path), "本地学校密钥文件"
    except (OSError, ValueError, TypeError):
        return "", "本地学校密钥不可读，请重新选择文件或在页面填写"
