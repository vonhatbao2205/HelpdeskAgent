"""Cấu hình đọc từ biến môi trường hoặc file .env ở thư mục gốc của repo."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from .harness.context import ContextManager
from .harness.guards import Budget
from .models import FallbackModel, ModelClient, ModelInfo, OpenAICompatModel

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
VAR_DIR = ROOT / "var"


class ConfigError(Exception):
    pass


@dataclass(frozen=True)
class Provider:
    base_url: str
    key_names: tuple[str, ...]  # biến môi trường chứa API key, lấy biến đầu tiên có giá trị
    info: ModelInfo
    extra_body: dict[str, Any] = field(default_factory=dict)


PROVIDERS = {
    # https://www.fit.hcmus.edu.vn/llm-services/: giá là giá danh nghĩa dùng để tính hạn mức.
    "fitai": Provider(
        "https://api-fit.hcmus.edu.vn/v1",
        ("FITAI_API_KEY", "API_KEY"),
        ModelInfo("Qwen-27B", 65_536, 4_000, 0.40, 1.00),
    ),
    # https://docs.deploy.com. Endpoint -cdn dành cho nơi gọi ở ngoài nước Mỹ.
    "deploy": Provider(
        "https://api-cdn.deploy.com/api/v1",
        ("DEPLOY_API_KEY",),
        ModelInfo("deepseek-ai/deepseek-v4.1-flash-1017", 1_000_000, 4_000, 0.10, 0.35, cached_price=0.003),
        # Không tắt hẳn suy luận: đo ngày 13/12/2026, với "none" thì 6/48 câu tiếng Việt bị vỡ chữ
        # ("hỗ tr<|endoftext|>"), còn "low" và "high" thì 0/48.
        {"reasoning_effort": "low"},
    ),
}


def model_from_env() -> ModelClient:
    """`HELPDESK_PROVIDER` là một tên hoặc nhiều tên cách nhau bằng dấu phẩy: tên đầu là chính, sau là dự phòng.

    Không khai thì dùng nhà cung cấp đầu tiên đã có API key.
    """
    load_dotenv(ROOT / ".env")
    names = [name.strip() for name in os.environ.get("HELPDESK_PROVIDER", "").split(",") if name.strip()]
    if not names:
        names = [name for name, provider in PROVIDERS.items() if _key(provider)][:1]
    if not names:
        raise ConfigError("Chưa có API key: sao chép .env.example thành .env rồi điền key.")
    models = [_client(name) for name in names]
    return models[0] if len(models) == 1 else FallbackModel(models)


def _client(name: str) -> OpenAICompatModel:
    provider = _custom() if name == "custom" else PROVIDERS.get(name)
    if provider is None:
        raise ConfigError(
            f"HELPDESK_PROVIDER không có {name!r}; chọn trong: {', '.join([*PROVIDERS, 'custom'])}"
        )
    key = _key(provider)
    if not key:
        raise ConfigError(f"Nhà cung cấp {name!r} cần {' hoặc '.join(provider.key_names)} trong .env")
    return OpenAICompatModel(
        provider.info, api_key=key, base_url=provider.base_url, extra_body=provider.extra_body or None
    )


def _key(provider: Provider) -> str | None:
    return next((value for name in provider.key_names if (value := os.environ.get(name))), None)


def _custom() -> Provider:
    """Endpoint tương thích OpenAI bất kỳ, khai bằng biến môi trường."""
    url, model = os.environ.get("HELPDESK_BASE_URL"), os.environ.get("HELPDESK_MODEL")
    if not url or not model:
        raise ConfigError("Nhà cung cấp 'custom' cần HELPDESK_BASE_URL và HELPDESK_MODEL trong .env")
    info = ModelInfo(
        model,
        context_window=_number("HELPDESK_CONTEXT_WINDOW", 64_000),
        max_output_tokens=_number("HELPDESK_MAX_OUTPUT_TOKENS", 4_000),
    )
    return Provider(url, ("HELPDESK_API_KEY",), info)


def _number(name: str, default: int) -> int:
    raw = os.environ.get(name) or str(default)
    if not raw.isdigit() or int(raw) == 0:
        raise ConfigError(f"{name} phải là số nguyên dương, đang là {raw!r}")
    return int(raw)


def default_context() -> ContextManager:
    """Nén khi lịch sử quá 14.000 token, dù model nhận được nhiều hơn thế.

    Mỗi bước gửi lại toàn bộ lịch sử, nên để tới gần đầy context window mới nén thì hai bước đã hết ngân sách token
    của một lượt; với model có window 1 triệu token thì không bao giờ nén.
    """
    return ContextManager(max_history_tokens=14_000, retain_tokens=4_000)


def default_budget(max_steps: int = 8) -> Budget:
    """Mỗi lượt tối đa $0,05; mỗi hội thoại tối đa $0,5, một phần tư hạn mức ngày của key FIT-AI."""
    return Budget(
        max_steps=max_steps,
        max_tokens=120_000,
        max_seconds=120,
        max_cost_usd=0.05,
        max_session_cost_usd=0.50,
        grace_call=True,
    )
