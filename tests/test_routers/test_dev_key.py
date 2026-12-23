"""The unauthenticated dev-key route must be opt-in."""

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from app.config import config
from app.main import app


@pytest.mark.parametrize(("enabled", "env"), [(False, "development"), (True, "production")])
def test_dev_key_closed(enabled: bool, env: str) -> None:
    with (
        patch.object(config, "enable_dev_key", enabled),
        patch.object(config, "app_env", env),
        patch("app.routers.api_keys.api_key_service.create_key") as create,
    ):
        response = TestClient(app).get("/v1/auth/dev-key")
    assert response.status_code == 404
    create.assert_not_called()


def test_dev_key_opt_in_gives_non_admin_key() -> None:
    with (
        patch.object(config, "enable_dev_key", True),
        patch.object(config, "app_env", "development"),
        patch("app.routers.api_keys.api_key_service.create_key") as create,
    ):
        create.return_value = ("plain-key", None)
        response = TestClient(app).get("/v1/auth/dev-key")
    assert response.status_code == 200
    assert create.call_args.kwargs["role"] == "user"
