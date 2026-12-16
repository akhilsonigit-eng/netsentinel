
import os
from pathlib import Path
from dotenv import load_dotenv

# Find the project root directory
BASE_DIR = Path(__file__).resolve().parents[2]

# Load environment variables from .env
load_dotenv(BASE_DIR / ".env")


class Settings:
    PROJECT_NAME = os.getenv(
        "PROJECT_NAME",
        "NetSentinel"
    )

    PROJECT_VERSION = os.getenv(
        "PROJECT_VERSION",
        "1.0.0"
    )

    API_V1_PREFIX = os.getenv(
        "API_V1_PREFIX",
        "/api/v1"
    )

    ENVIRONMENT = os.getenv(
        "ENVIRONMENT",
        "development"
    )

    DEBUG = os.getenv(
        "DEBUG",
        "false"
    ).lower() == "true"


settings = Settings()
