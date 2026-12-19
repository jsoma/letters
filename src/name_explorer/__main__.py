"""CLI entrypoint: `python -m name_explorer` serves the FastAPI app on 0.0.0.0:8770."""

from __future__ import annotations

import os

import uvicorn


def main() -> None:
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8770"))
    uvicorn.run("name_explorer.app:app", host=host, port=port)


if __name__ == "__main__":
    main()
