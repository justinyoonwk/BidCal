"""Start the API with uvicorn. --nodelay uses bidcal.serving.nodelay.H11NoDelay (the uvicorn
CLI only accepts auto/h11/httptools for --http, the Python API accepts a protocol class)."""
import argparse

import uvicorn

from bidcal.serving.nodelay import H11NoDelay


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8008)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--nodelay", action="store_true")
    a = ap.parse_args()
    uvicorn.run("bidcal.serving.app:app", host="127.0.0.1", port=a.port, workers=a.workers,
                log_level="warning", http=H11NoDelay if a.nodelay else "h11")


if __name__ == "__main__":
    main()
