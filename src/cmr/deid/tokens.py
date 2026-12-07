"""Creates deterministic HMAC tokens with a private salt and a local mapping."""
from __future__ import annotations

import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets

from cmr.deid.rules import TOKEN_PREFIXES, is_token
from cmr.paths import PROJECT_ROOT

DEFAULT_PRIVATE_RELDIR = Path("data") / "intake" / "_private"
SALT_FILENAME = "salt.key"
ID_MAP_FILENAME = "id_map.json"
UID_ROOT = "2.25."


def _write_private_bytes(path: Path, data: bytes) -> None:
    """Writes a private file atomically with mode 0600."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path.parent, 0o700)
    except OSError:
        pass
    tmp_path = path.parent / f".{path.name}.{secrets.token_hex(6)}.tmp"
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    fd = os.open(str(tmp_path), flags, 0o600)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.chmod(tmp_path, 0o600)
        os.replace(tmp_path, path)
        os.chmod(path, 0o600)
    except BaseException:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


class TokenCollisionError(RuntimeError):
    """Signals that two different original values give the same token."""


class TokenStore:
    """Creates stable HMAC-SHA256 tokens and store the local reverse map."""

    def __init__(
        self,
        private_dir: Path | None = None,
        *,
        dry_run: bool = False,
    ) -> None:
        self.private_dir = (
            Path(private_dir).resolve()
            if private_dir is not None
            else (PROJECT_ROOT / DEFAULT_PRIVATE_RELDIR).resolve()
        )
        self.dry_run = dry_run
        self.salt_path = self.private_dir / SALT_FILENAME
        self.id_map_path = self.private_dir / ID_MAP_FILENAME
        self._salt = self._load_or_create_salt()
        self._id_map: dict[str, str] = self._load_id_map()
        self._dirty = False

    def _load_or_create_salt(self) -> bytes:
        """Loads the existing salt or create one when dry_run is False."""
        if self.salt_path.is_file():
            raw = self.salt_path.read_text(encoding="utf-8").strip()
            if raw:
                return bytes.fromhex(raw) if _is_hex_key(raw) else raw.encode("utf-8")
        new_salt = secrets.token_bytes(32)
        if not self.dry_run:
            _write_private_bytes(self.salt_path, (new_salt.hex() + "\n").encode("utf-8"))
        return new_salt

    def _load_id_map(self) -> dict[str, str]:
        """Loads the existing token-to-original map when present."""
        if not self.id_map_path.is_file():
            return {}
        data = json.loads(self.id_map_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return {}
        return {str(k): str(v) for k, v in data.items()}

    def _record(self, token: str, original: str) -> None:
        """Records token -> original. Refuses a token that maps to a different value."""
        existing = self._id_map.get(token)
        if existing is None:
            self._id_map[token] = original
            self._dirty = True
        elif existing != original:
            # Keeps both values out of the message.
            raise TokenCollisionError("token_collision")

    def digest(self, value: str, *, domain: str = "value") -> str:
        """Returns a 12-hex-character HMAC-SHA256 digest for value."""
        payload = f"{domain}:{value}".encode("utf-8")
        return hmac.new(self._salt, payload, hashlib.sha256).hexdigest()[:12]

    def tokenize(self, value: str, kind: str = "id") -> str:
        """Returns a deterministic token for value and records the reverse map."""
        cleaned = value.strip()
        if not cleaned or is_token(cleaned):
            return cleaned
        prefix = TOKEN_PREFIXES.get(kind, "TX")
        token = f"{prefix}_{self.digest(cleaned, domain='value')}"
        self._record(token, cleaned)
        return token

    def file_token(self, key: str) -> str:
        """Returns a deterministic token for an input file identifier."""
        token = f"FL_{self.digest(key, domain='file')}"
        self._record(token, key)
        return token

    def dir_token(self, key: str) -> str:
        """Returns a deterministic token for an input folder identifier."""
        token = f"DR_{self.digest(key, domain='dir')}"
        self._record(token, key)
        return token

    def series_token(self, series_uid: str) -> str:
        """Returns a 12-hex-character token for a DICOM series identifier."""
        cleaned = series_uid.strip()
        hex_part = self.digest(cleaned, domain="series")
        map_key = f"SE_{hex_part}"
        self._record(map_key, cleaned)
        return hex_part

    def uid_for(self, original_uid: str) -> str:
        """Returns a deterministic DICOM UID under the local 2.25 root."""
        cleaned = original_uid.strip()
        raw = hmac.new(self._salt, f"uid:{cleaned}".encode("utf-8"), hashlib.sha256).digest()
        uid_int = int.from_bytes(raw[:16], "big")
        new_uid = f"{UID_ROOT}{uid_int}"
        self._record(new_uid, cleaned)
        return new_uid

    def date_shift_days(self, patient_key: str) -> int:
        """Returns a fixed random negative day offset for one patient."""
        raw = hmac.new(
            self._salt,
            f"date_shift:{patient_key.strip()}".encode("utf-8"),
            hashlib.sha256,
        ).digest()
        span = 1825 - 31 + 1
        offset = 31 + (int.from_bytes(raw[:4], "big") % span)
        return -offset

    def time_shift_seconds(self, patient_key: str) -> int:
        """Returns a fixed random time-of-day shift in seconds for one patient."""
        raw = hmac.new(
            self._salt,
            f"time_shift:{patient_key.strip()}".encode("utf-8"),
            hashlib.sha256,
        ).digest()
        span = 85800 - 600 + 1
        return 600 + (int.from_bytes(raw[:4], "big") % span)

    def save(self) -> None:
        """Persists id_map.json with mode 0600 unless dry_run is True."""
        if self.dry_run:
            return
        if not self.salt_path.is_file():
            _write_private_bytes(self.salt_path, (self._salt.hex() + "\n").encode("utf-8"))
        if self._dirty or not self.id_map_path.is_file():
            body = json.dumps(self._id_map, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
            _write_private_bytes(self.id_map_path, body.encode("utf-8"))
            self._dirty = False
        # Sets the private mode again, also when another tool changed it.
        for path in (self.salt_path, self.id_map_path):
            os.chmod(path, 0o600)


def _is_hex_key(text: str) -> bool:
    """Returns True if text is an even-length hexadecimal string."""
    if len(text) < 32 or len(text) % 2 != 0:
        return False
    try:
        bytes.fromhex(text)
    except ValueError:
        return False
    return True
