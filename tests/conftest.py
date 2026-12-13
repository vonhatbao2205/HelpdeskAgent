import pytest

from helpdesk.config import DATA_DIR
from helpdesk.shop.store import ShopStore
from helpdesk.shop.tools import build_registry


@pytest.fixture(scope="session")
def store():
    return ShopStore(DATA_DIR)


@pytest.fixture
def registry(store):
    return build_registry(store)
