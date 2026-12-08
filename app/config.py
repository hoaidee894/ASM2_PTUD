import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    DATABASE_URL: str = os.getenv("DATABASE_URL", "postgresql://postgres:hoai123@localhost:5432/ASM2_PTUD")
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    OPENAI_BASE_URL: str = os.getenv("OPENAI_BASE_URL", "https://generativelanguage.googleapis.com/v1beta/openai/")
    OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gemini-3.5-flash-lite")
    APP_API_KEY: str = os.getenv("APP_API_KEY", "poly_secret_api_key_2026")


settings = Settings()