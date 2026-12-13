"""Cấu hình đọc từ biến môi trường hoặc file .env ở thư mục gốc của repo."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

from .harness.context import ContextManager
from .harness.guards import Budget
from .models import FallbackModel, ModelClient, ModelInfo, OpenAICompatModel

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
VAR_DIR = ROOT / "var"

FITAI_URL = "https://api-fit.hcmus.edu.vn/v1"

# Thông số công bố tại https://www.fit.hcmus.edu.vn/llm-services/ (giá là giá danh nghĩa dùng để tính hạn mức).
KNOWN_MODELS = {
    "Qwen-27B": ModelInfo("Qwen-27B", 65_536, 4_000, 0.40, 1.00),
    "Qwen-27B-Long": ModelInfo("Qwen-27B-Long", 262_144, 10_000, 0.40, 1.00),
}


class ConfigError(Exception):
    pass


def model_from_env() -> ModelClient:
    load_dotenv(ROOT / ".env")
    api_key = os.environ.get("FITAI_API_KEY") or os.environ.get("API_KEY")
    if not api_key:
        raise ConfigError("Chưa có API key: sao chép .env.example thành .env rồi điền API_KEY.")
    base_url = os.environ.get("HELPDESK_BASE_URL") or FITAI_URL
    main = _client(os.environ.get("HELPDESK_MODEL") or "Qwen-27B", api_key, base_url)
    backup = os.environ.get("HELPDESK_FALLBACK_MODEL")
    if not backup:
        return main
    # Model dự phòng có thể ở nhà cung cấp khác; không khai thì dùng chung endpoint và key với model chính.
    backup_key = os.environ.get("HELPDESK_FALLBACK_API_KEY") or api_key
    backup_url = os.environ.get("HELPDESK_FALLBACK_BASE_URL") or base_url
    return FallbackModel([main, _client(backup, backup_key, backup_url)])


def _client(name: str, api_key: str, base_url: str) -> OpenAICompatModel:
    info = KNOWN_MODELS.get(name) or ModelInfo(
        name,
        context_window=_number("HELPDESK_CONTEXT_WINDOW", 64_000),
        max_output_tokens=_number("HELPDESK_MAX_OUTPUT_TOKENS", 4_000),
    )
    return OpenAICompatModel(info, api_key=api_key, base_url=base_url)


def _number(name: str, default: int) -> int:
    raw = os.environ.get(name) or str(default)
    if not raw.isdigit() or int(raw) == 0:
        raise ConfigError(f"{name} phải là số nguyên dương, đang là {raw!r}")
    return int(raw)


def default_context() -> ContextManager:
    """Nén khi lịch sử quá khoảng 14.000 token, sớm hơn nhiều so với giới hạn 64K của model.

    Mỗi bước gửi lại toàn bộ lịch sử, nên để tới gần đầy mới nén thì hai bước đã hết ngân sách token của một lượt.
    """
    return ContextManager(threshold_ratio=0.22, retain_ratio=0.06)


def default_budget(max_steps: int = 8) -> Budget:
    """Mỗi lượt tối đa $0,05; mỗi hội thoại tối đa $0,5, tức một phần tư hạn mức $2 một ngày của key sinh viên."""
    return Budget(
        max_steps=max_steps,
        max_tokens=120_000,
        max_seconds=120,
        max_cost_usd=0.05,
        max_session_cost_usd=0.50,
        grace_call=True,
    )
