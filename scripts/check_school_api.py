"""Check school API reachability; --request explicitly sends one short model request."""
from pathlib import Path
import argparse
import socket
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.ai import APIError, SCHOOL_MODELS, complete
from src.credentials import school_credential


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=list(SCHOOL_MODELS), default="deepseek-v4-pro")
    parser.add_argument("--request", action="store_true", help="Send one short request using the local school credential")
    args = parser.parse_args()
    try:
        socket.getaddrinfo("apiai.sztu.edu.cn", 443)
    except socket.gaierror:
        print("DNS_FAILED: Cannot resolve apiai.sztu.edu.cn. Check the school hostname and campus network/VPN requirements. Authentication was not tested.")
        return 2
    print("DNS_OK: School hostname resolved.")
    if not args.request:
        print("No model request sent. Use --request to verify authentication and response.")
        return 0
    key, _ = school_credential()
    if not key:
        print("KEY_MISSING: Configure SCHOOL_API_KEY_FILE or SCHOOL_API_KEY locally.")
        return 3
    try:
        complete(key, args.model, [{"role":"user", "content":"请只回复：连接成功。"}],
                 SCHOOL_MODELS[args.model]["url"], max_tokens=1024 if args.model == "qwen3-32b" else 64)
    except APIError as error:
        print("API_FAILED: " + str(error))
        return 4
    print("API_OK: Received non-empty model content. No credential or response body logged.")
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
