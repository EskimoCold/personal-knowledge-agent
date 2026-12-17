MAX_AUDIO_BYTES = 20 * 1024 * 1024


def audio_format(data: bytes) -> str:
    """Validate the upload size and identify a supported FFmpeg demuxer."""
    if not data or len(data) > MAX_AUDIO_BYTES:
        raise ValueError("Upload an audio file up to 20 MiB.")
    if data.startswith(b"OggS"):
        return "ogg"
    if data.startswith(b"fLaC"):
        return "flac"
    if data.startswith(b"\x1a\x45\xdf\xa3"):
        return "matroska"
    if data.startswith(b"RIFF") and data[8:12] == b"WAVE":
        return "wav"
    if data[4:8] == b"ftyp":
        return "mov"
    if data.startswith(b"ID3") or _is_mpeg_audio(data):
        return "mp3"
    raise ValueError("Upload an Ogg, MP3, WAV, M4A, FLAC, or WebM audio file.")


def _is_mpeg_audio(data: bytes) -> bool:
    if len(data) < 4:
        return False
    flags, rate = data[1:3]
    return (
        data[0] == 0xFF
        and flags & 0xE0 == 0xE0
        and flags & 0x18 != 0x08  # MPEG version must not be reserved.
        and flags & 0x06 != 0  # MPEG audio layer must be specified.
        and rate & 0xF0 != 0xF0  # Bitrate must not be reserved.
        and rate & 0x0C != 0x0C  # Sample rate must not be reserved.
    )
