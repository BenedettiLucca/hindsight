import json
from types import SimpleNamespace
from typing import Any, cast

import pytest

from hindsight_api.engine.retain import bank_utils

_DEFAULT_POLICY = {"enabled": True, "rules": [{"on": "sensitive_data", "action": "redact"}]}


def test_new_bank_config_uses_builtin_memory_defense_when_template_omits_it(monkeypatch):
    monkeypatch.setattr(bank_utils, "get_config", lambda: SimpleNamespace(default_bank_template=None))

    assert bank_utils._initial_bank_config() == {"memory_defense": _DEFAULT_POLICY}


def test_new_bank_config_preserves_valid_explicit_template_policy(monkeypatch):
    explicit_policy = {"enabled": True, "rules": [{"on": "sensitive_data", "action": "block"}]}
    monkeypatch.setattr(
        bank_utils,
        "get_config",
        lambda: SimpleNamespace(default_bank_template={"bank": {"memory_defense": explicit_policy}}),
    )

    assert bank_utils._initial_bank_config() == {"memory_defense": explicit_policy}


@pytest.mark.asyncio
async def test_new_bank_insert_persists_memory_defense_config(monkeypatch):
    class CaptureConnection:
        query: str
        args: tuple[Any, ...]

        async def fetchval(self, query: str, *args: Any) -> Any:
            if "bank_aliases" in query:
                return None
            self.query = query
            self.args = args
            return args[0]

    conn = CaptureConnection()

    async def no_vector_indexes(*_args, **_kwargs):
        return None

    monkeypatch.setattr(bank_utils, "create_bank_vector_indexes", no_vector_indexes)
    monkeypatch.setattr(bank_utils, "get_config", lambda: SimpleNamespace(default_bank_template=None))

    created = await bank_utils.create_bank_row_on_conn(
        cast(Any, conn), "synthetic-defense-bank", ops=cast(Any, object())
    )

    assert created is True
    assert "config" in conn.query
    assert json.loads(conn.args[-1]) == {"memory_defense": _DEFAULT_POLICY}


def test_invalid_default_memory_defense_policy_falls_back(monkeypatch):
    invalid_policy = {"enabled": True, "rules": [{"on": "sensitive_data", "action": "missing"}]}
    monkeypatch.setattr(
        bank_utils,
        "get_config",
        lambda: SimpleNamespace(default_bank_template={"bank": {"memory_defense": invalid_policy}}),
    )

    assert bank_utils._initial_bank_config() == {"memory_defense": _DEFAULT_POLICY}
