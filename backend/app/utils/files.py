"""Upload validation: trust content (magic bytes), never the client's filename or MIME type."""
from __future__ import annotations

import re
import unicodedata
import zipfile
from dataclasses import dataclass
from io import BytesIO


@dataclass(frozen=True)
class Sniffed:
    kind: str  # image | audio | video | document
    ext: str
    mime: str


class UnsupportedFileError(ValueError):
    pass


def sanitize_filename(name: str | None, default: str = "file") -> str:
    """Strip directories, control chars and anything outside a conservative charset."""
    name = unicodedata.normalize("NFKC", name or "").replace("\\", "/").split("/")[-1]
    name = re.sub(r"[^\w.\- ]", "_", name).strip(" .")
    name = re.sub(r"\.{2,}", ".", name)
    return (name[:100] or default)


def sniff(data: bytes) -> Sniffed:
    h = data[:16]
    if h.startswith(b"\x89PNG\r\n\x1a\n"):
        return Sniffed("image", "png", "image/png")
    if h.startswith(b"\xff\xd8\xff"):
        return Sniffed("image", "jpg", "image/jpeg")
    if h[:6] in (b"GIF87a", b"GIF89a"):
        return Sniffed("image", "gif", "image/gif")
    if h[:4] == b"RIFF" and h[8:12] == b"WEBP":
        return Sniffed("image", "webp", "image/webp")
    if h.startswith(b"%PDF-"):
        return Sniffed("document", "pdf", "application/pdf")
    if h[:4] == b"PK\x03\x04":
        try:
            with zipfile.ZipFile(BytesIO(data)) as z:
                if "word/document.xml" in z.namelist() and "[Content_Types].xml" in z.namelist():
                    return Sniffed("document", "docx",
                                   "application/vnd.openxmlformats-officedocument.wordprocessingml.document")
        except zipfile.BadZipFile:
            pass
        raise UnsupportedFileError("ZIP archives are only accepted as .docx documents.")
    if h[:4] == b"RIFF" and h[8:12] == b"WAVE":
        return Sniffed("audio", "wav", "audio/wav")
    if h[:4] == b"RIFF" and h[8:12] == b"AVI ":
        return Sniffed("video", "avi", "video/x-msvideo")
    if h.startswith(b"ID3") or h[:2] in (b"\xff\xfb", b"\xff\xf3", b"\xff\xf2"):
        return Sniffed("audio", "mp3", "audio/mpeg")
    if h[:4] == b"OggS":
        return Sniffed("audio", "ogg", "audio/ogg")
    if h[:4] == b"fLaC":
        return Sniffed("audio", "flac", "audio/flac")
    if h[4:8] == b"ftyp":
        brand = data[8:12]
        if brand in (b"M4A ", b"M4B ", b"M4P "):
            return Sniffed("audio", "m4a", "audio/mp4")
        return Sniffed("video", "mp4", "video/mp4")
    if h[:4] == b"\x1a\x45\xdf\xa3":  # EBML: webm / mkv
        return Sniffed("video", "webm", "video/webm")
    raise UnsupportedFileError("Unsupported or unrecognised file type.")


ALLOWED_EXTENSIONS = {
    "image": {"png", "jpg", "jpeg", "gif", "webp"},
    "document": {"pdf", "docx"},
    "audio": {"wav", "mp3", "ogg", "flac", "m4a", "mp4", "webm"},
    "video": {"mp4", "webm", "mkv", "avi", "mov", "m4v"},
}


def extension_of(filename: str) -> str:
    return filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
