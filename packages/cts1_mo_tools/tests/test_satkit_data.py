from pathlib import Path

import pytest
import requests
from cts1_mo_tools import satkit_data


class _Response:
    content = b"table"

    def raise_for_status(self) -> None:
        pass


def test_fetches_only_missing_tables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "tab5.2a.txt").write_text("kept")
    fetched: list[str] = []

    def get(url: str, timeout: float) -> _Response:  # noqa: ARG001
        fetched.append(url.rsplit("/", 1)[1])
        return _Response()

    monkeypatch.setattr(requests, "get", get)
    satkit_data.ensure_iers_tables(tmp_path)
    assert fetched == ["tab5.2b.txt", "tab5.2d.txt"]
    assert (tmp_path / "tab5.2a.txt").read_text() == "kept"
    assert (tmp_path / "tab5.2d.txt").read_bytes() == b"table"


def test_offline_is_not_fatal(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def get(url: str, timeout: float) -> _Response:  # noqa: ARG001
        raise requests.ConnectionError(url)

    monkeypatch.setattr(requests, "get", get)
    satkit_data.ensure_iers_tables(tmp_path)  # Doesn't raise.
    assert not list(tmp_path.iterdir())
