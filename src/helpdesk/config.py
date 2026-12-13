"""Cấu hình đọc từ biến môi trường hoặc file .env ở thư mục gốc của repo."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

from .models import OpenAICompatModel

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
VAR_DIR = ROOT / "var"


class ConfigError(Exception):
    pass


def model_from_env() -> OpenAICompatModel:
    load_dotenv(ROOT / ".env")
    api_key = os.environ.get("FITAI_API_KEY") or os.environ.get("API_KEY")
    if not api_key:
        raise ConfigError("Chưa có API key: sao chép .env.example thành .env rồi điền API_KEY.")
    return OpenAICompatModel(
        api_key=api_key,
        base_url=os.environ.get("HELPDESK_BASE_URL", "https://api-fit.hcmus.edu.vn/v1"),
        # Qwen-27B: context 64K, output tối đa 4.000 token. Bản Long (256K) chỉ dùng khi tràn context.
        model=os.environ.get("HELPDESK_MODEL", "Qwen-27B"),
        long_model=os.environ.get("HELPDESK_LONG_MODEL", "Qwen-27B-Long"),
        max_output_tokens=4000,
    )
