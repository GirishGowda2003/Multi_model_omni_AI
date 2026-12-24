"""Validated, owner-scoped file storage. Stored names are generated (never user-controlled)."""
from __future__ import annotations

import asyncio
import hashlib
import logging
import uuid
from io import BytesIO
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from app.config import Settings
from app.database.repository import Repository
from app.utils.errors import FileTooLargeError, InvalidFileError, NotFoundError
from app.utils.files import ALLOWED_EXTENSIONS, UnsupportedFileError, extension_of, sanitize_filename, sniff

logger = logging.getLogger(__name__)
Image.MAX_IMAGE_PIXELS = 50_000_000  # decompression-bomb guard: Pillow raises above 2x this
MAX_IMAGE_SIDE = 2048
MAX_GENERATED_IMAGE_SIDE = 4096


class UploadService:
    def __init__(self, repo: Repository, settings: Settings):
        self.repo = repo
        self.s = settings
        self.root = Path(settings.upload_dir).resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def limit_bytes(self, kind: str) -> int:
        mb = {"image": self.s.max_image_mb, "audio": self.s.max_audio_mb,
              "video": self.s.max_video_mb, "document": self.s.max_document_mb}[kind]
        return mb * 1024 * 1024

    @property
    def absolute_max_bytes(self) -> int:
        return max(self.limit_bytes(k) for k in ("image", "audio", "video", "document"))

    def _owner_dir(self, owner: str) -> Path:
        d = self.root / owner
        d.mkdir(parents=True, exist_ok=True)
        return d

    @staticmethod
    def _sanitize_image(data: bytes, *, source: str = "user") -> tuple[bytes, str, str]:
        """Re-encode: proves it is a real image, strips EXIF/GPS and embedded payloads, bounds size.
        Generated 4K studio images keep higher max dimensions and lossless PNG output."""
        try:
            img = Image.open(BytesIO(data))
            img.load()
        except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError) as exc:
            raise InvalidFileError(f"Image could not be decoded: {type(exc).__name__}") from exc
        max_side = MAX_GENERATED_IMAGE_SIDE if source == "generated" else MAX_IMAGE_SIDE
        img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        out = BytesIO()
        if source == "generated":
            img.convert("RGB" if img.mode not in ("RGBA", "LA") else "RGBA").save(out, "PNG", optimize=False)
            return out.getvalue(), "png", "image/png"
        if img.mode in ("RGBA", "LA", "P"):
            img.convert("RGBA").save(out, "PNG")
            return out.getvalue(), "png", "image/png"
        img.convert("RGB").save(out, "JPEG", quality=92)
        return out.getvalue(), "jpg", "image/jpeg"

    def _save_sync(self, owner: str, filename: str, data: bytes, source: str) -> dict:
        if not data:
            raise InvalidFileError("File is empty.")
        try:
            sn = sniff(data)
        except UnsupportedFileError as exc:
            raise InvalidFileError(str(exc)) from exc
        limit = self.limit_bytes(sn.kind)
        if len(data) > limit:
            raise FileTooLargeError(f"{sn.kind.title()} files are limited to {limit // (1024 * 1024)} MB.")
        clean = sanitize_filename(filename)
        claimed = extension_of(clean)
        if source == "user" and claimed not in ALLOWED_EXTENSIONS[sn.kind]:
            raise InvalidFileError(f"File extension '.{claimed}' does not match its {sn.kind} content.")
        ext, mime = sn.ext, sn.mime
        if sn.kind == "image":
            data, ext, mime = self._sanitize_image(data, source=source)
        stored = f"{uuid.uuid4().hex}.{ext}"
        path = self._owner_dir(owner) / stored
        path.write_bytes(data)
        path.chmod(0o600)
        return self.repo.create_upload(
            id=uuid.uuid4().hex, owner_id=owner, kind=sn.kind, original_name=clean, stored_name=stored,
            mime=mime, size=len(data), sha256=hashlib.sha256(data).hexdigest(), source=source)

    async def save(self, owner: str, filename: str, data: bytes, source: str = "user") -> dict:
        return await asyncio.to_thread(self._save_sync, owner, filename, data, source)

    def path_of(self, owner: str, meta: dict) -> Path:
        p = (self.root / owner / meta["stored_name"]).resolve()
        if self.root not in p.parents:  # defence in depth against traversal
            raise NotFoundError("File not found.")
        return p

    def get_meta(self, owner: str, upload_id: str) -> dict:
        meta = self.repo.get_upload(owner, upload_id)
        if not meta:
            raise NotFoundError("File not found.")
        return meta

    def read_bytes(self, owner: str, upload_id: str) -> tuple[dict, bytes]:
        meta = self.get_meta(owner, upload_id)
        p = self.path_of(owner, meta)
        if not p.exists():
            raise NotFoundError("File content is missing.")
        return meta, p.read_bytes()

    def delete(self, owner: str, upload_id: str) -> bool:
        meta = self.repo.delete_upload(owner, upload_id)
        if not meta:
            return False
        try:
            self.path_of(owner, meta).unlink(missing_ok=True)
        except OSError:
            logger.warning("Could not remove file for upload %s", upload_id)
        return True


async def read_limited(upload_file, max_bytes: int) -> bytes:
    """Read an UploadFile in chunks, aborting as soon as it exceeds max_bytes (no unbounded buffering)."""
    buf = bytearray()
    while chunk := await upload_file.read(1024 * 1024):
        buf.extend(chunk)
        if len(buf) > max_bytes:
            raise FileTooLargeError(f"File exceeds the {max_bytes // (1024 * 1024)} MB limit.")
    return bytes(buf)
