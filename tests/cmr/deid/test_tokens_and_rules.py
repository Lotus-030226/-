"""Tests for token generation, private permissions, and rule validators."""
from __future__ import annotations

import json
from pathlib import Path
import stat

import pytest

from cmr.deid.rules import is_token, is_valid_taiwan_id
from cmr.deid.tokens import TokenStore


@pytest.mark.parametrize(
    ("candidate", "expected"),
    [
        ("A123456789", True),
        ("B120863158", True),
        ("A123456780", False),
        ("A323456789", False),
        ("1234567890", False),
        ("A12345678", False),
    ],
)
def test_taiwan_id_checksum(candidate: str, expected: bool) -> None:
    """Validate Taiwan national ID checksum acceptance and rejection."""
    assert is_valid_taiwan_id(candidate) is expected


def test_token_store_stability_and_permissions(tmp_path: Path) -> None:
    """Create 0600 salt and id_map files and keep tokens deterministic across reloads."""
    priv = tmp_path / "private"
    store1 = TokenStore(private_dir=priv)
    tok_a = store1.tokenize("99887766", "id")
    tok_b = store1.tokenize("99887766", "id")
    assert tok_a == tok_b
    assert is_token(tok_a)
    assert len(tok_a) == 15
    store1.save()

    salt_mode = stat.S_IMODE(store1.salt_path.stat().st_mode)
    map_mode = stat.S_IMODE(store1.id_map_path.stat().st_mode)
    assert salt_mode == 0o600
    assert map_mode == 0o600

    saved_map = json.loads(store1.id_map_path.read_text(encoding="utf-8"))
    assert saved_map[tok_a] == "99887766"

    store2 = TokenStore(private_dir=priv)
    assert store2.tokenize("99887766", "id") == tok_a
    assert store2.uid_for("1.2.3.4.5") == store1.uid_for("1.2.3.4.5")
    assert store2.date_shift_days("99887766") == store1.date_shift_days("99887766")
    assert store2.date_shift_days("99887766") != 0


def test_token_store_dry_run_writes_nothing(tmp_path: Path) -> None:
    """Ensure dry_run creates neither salt.key nor id_map.json."""
    priv = tmp_path / "private_dry"
    store = TokenStore(private_dir=priv, dry_run=True)
    tok = store.tokenize("Alice Example", "name")
    assert is_token(tok)
    store.save()
    assert not priv.exists()


def test_token_collision_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Review item 12: two values with one token raise instead of overwriting the map."""
    from cmr.deid.tokens import TokenCollisionError

    store = TokenStore(private_dir=tmp_path / "priv")
    monkeypatch.setattr(store, "digest", lambda value, domain="value": "0" * 12)
    tok = store.tokenize("first value", "id")
    assert store.tokenize("first value", "id") == tok
    with pytest.raises(TokenCollisionError) as info:
        store.tokenize("second value", "id")
    assert "value" not in str(info.value)
    store.file_token("other key")
    with pytest.raises(TokenCollisionError):
        store.file_token("another key")
    assert store._id_map[tok] == "first value"


def test_save_restores_private_mode(tmp_path: Path) -> None:
    """Review 2 suggestion: save() sets mode 0600 again on existing private files."""
    store = TokenStore(private_dir=tmp_path / "priv")
    store.tokenize("Some Value", "name")
    store.save()
    store.salt_path.chmod(0o644)
    store.id_map_path.chmod(0o644)
    TokenStore(private_dir=tmp_path / "priv").save()
    assert stat.S_IMODE(store.salt_path.stat().st_mode) == 0o600
    assert stat.S_IMODE(store.id_map_path.stat().st_mode) == 0o600
