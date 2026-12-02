"""Run the NN Player API: `python -m serving` (configuration from environment, see config.py)."""
import logging

import uvicorn

from serving.app import create_app
from serving.config import ServingSettings


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    settings = ServingSettings.from_env()
    uvicorn.run(create_app(settings), host=settings.host, port=settings.port)


if __name__ == "__main__":
    main()
