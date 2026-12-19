import json
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

import src.models.rollback as rollback_module


def make_version(version, status="passed"):
    return SimpleNamespace(
        version=str(version),
        run_id=f"run_{version}",
        tags={"validation_status": status},
    )


@pytest.fixture
def mock_registry(monkeypatch, tmp_path):

    client = Mock()

    monkeypatch.setattr(
        rollback_module.mlflow,
        "set_tracking_uri",
        Mock(),
    )

    monkeypatch.setattr(
        rollback_module,
        "MlflowClient",
        lambda: client,
    )

    monkeypatch.setattr(
        rollback_module,
        "ARTIFACTS_DIR",
        tmp_path,
    )

    versions = {
        "champion": make_version(5),
        "previous_champion": make_version(2),
    }

    client.get_model_version_by_alias.side_effect = (
        lambda name, alias: versions[alias]
    )

    return client


def test_rollback_previous_champion(
    mock_registry, tmp_path
):

    rollback_module.rollback()

    name = rollback_module.REGISTERED_MODEL_NAME

    assert (
        mock_registry.set_registered_model_alias
        .call_args_list
    ) == [
        call(name, "champion", "2"),
        call(name, "previous_champion", "5"),
    ]

    report_path = (
        tmp_path
        / "monitoring"
        / "rollback_v5_to_v2.json"
    )

    assert report_path.exists()

    report = json.loads(
        report_path.read_text(encoding="utf-8")
    )

    assert report["from_version"] == "5"
    assert report["to_version"] == "2"
    assert report["status"] == "registry_updated"
    assert report["restart_required"] is True


def test_rollback_explicit_version(mock_registry):

    mock_registry.get_model_version.return_value = (
        make_version(1)
    )

    rollback_module.rollback(target_version=1)

    name = rollback_module.REGISTERED_MODEL_NAME

    mock_registry.get_model_version.assert_called_once_with(
        name, "1"
    )

    assert (
        mock_registry.set_registered_model_alias
        .call_args_list
    ) == [
        call(name, "champion", "1"),
        call(name, "previous_champion", "5"),
    ]


@pytest.mark.parametrize(
    "status",
    ["failed", "pending"],
)
def test_rollback_rejects_unvalidated_model(
    mock_registry, tmp_path, status
):

    mock_registry.get_model_version.return_value = (
        make_version(3, status)
    )

    with pytest.raises(
        RuntimeError,
        match="has not passed",
    ):
        rollback_module.rollback(target_version=3)

    mock_registry.set_registered_model_alias.assert_not_called()

    assert not list(tmp_path.rglob("*.json"))


def test_rollback_rejects_current_champion(
    mock_registry
):

    mock_registry.get_model_version.return_value = (
        make_version(5)
    )

    with pytest.raises(
        RuntimeError,
        match="already champion",
    ):
        rollback_module.rollback(target_version=5)

    mock_registry.set_registered_model_alias.assert_not_called()
