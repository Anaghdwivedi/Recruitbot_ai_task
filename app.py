"""Launcher for the Interactive Architectural Vision Web Platform."""

import argparse
import uvicorn

from src.web.api import create_app

app = create_app()


def main() -> None:
    parser = argparse.ArgumentParser(description="Start Architectural Wall & Opening Studio.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host.")
    parser.add_argument("--port", type=int, default=8050, help="Bind port.")
    args = parser.parse_args()
    uvicorn.run("app:app", host=args.host, port=args.port, reload=False)


if __name__ == "__main__":
    main()
