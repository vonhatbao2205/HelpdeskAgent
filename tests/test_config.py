import pytest

from helpdesk import config
from helpdesk.config import ConfigError, model_from_env
from helpdesk.models import FallbackModel


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch, tmp_path):
    """Không đọc .env thật của người chạy test."""
    monkeypatch.setattr(config, "ROOT", tmp_path)
    for name in ("API_KEY", "FITAI_API_KEY", "DEPLOY_API_KEY", "HELPDESK_API_KEY", "HELPDESK_PROVIDER"):
        monkeypatch.delenv(name, raising=False)


def test_fitai_is_preferred_when_both_keys_are_available(monkeypatch):
    monkeypatch.setenv("API_KEY", "k1")
    assert model_from_env().info.name == "Qwen-27B"
    monkeypatch.setenv("DEPLOY_API_KEY", "k2")
    assert model_from_env().info.name == "Qwen-27B"


def test_explicit_deploy_overrides_fitai_default(monkeypatch):
    monkeypatch.setenv("API_KEY", "k1")
    monkeypatch.setenv("DEPLOY_API_KEY", "k2")
    monkeypatch.setenv("HELPDESK_PROVIDER", "deploy")
    assert "deepseek" in model_from_env().info.name


def test_deploy_is_chosen_when_only_its_key_is_available(monkeypatch):
    monkeypatch.setenv("DEPLOY_API_KEY", "k2")
    assert "deepseek" in model_from_env().info.name


def test_explicit_order_builds_a_fallback_chain(monkeypatch):
    monkeypatch.setenv("API_KEY", "k1")
    monkeypatch.setenv("DEPLOY_API_KEY", "k2")
    monkeypatch.setenv("HELPDESK_PROVIDER", "fitai, deploy")
    model = model_from_env()
    assert isinstance(model, FallbackModel) and model.info.name == "Qwen-27B"


def test_custom_endpoint(monkeypatch):
    values = {
        "PROVIDER": "custom",
        "BASE_URL": "http://x/v1",
        "MODEL": "m",
        "API_KEY": "k",
        "CONTEXT_WINDOW": "8000",
    }
    for name, value in values.items():
        monkeypatch.setenv(f"HELPDESK_{name}", value)
    assert model_from_env().info.context_window == 8000
    monkeypatch.setenv("HELPDESK_CONTEXT_WINDOW", "nhiều")
    with pytest.raises(ConfigError, match="HELPDESK_CONTEXT_WINDOW"):
        model_from_env()


@pytest.mark.parametrize(
    ("provider", "message"),
    [(None, "Chưa có API key"), ("deploy", "DEPLOY_API_KEY"), ("abc", "không có 'abc'")],
)
def test_missing_settings_are_explained(monkeypatch, provider, message):
    if provider:
        monkeypatch.setenv("HELPDESK_PROVIDER", provider)
    with pytest.raises(ConfigError, match=message):
        model_from_env()
