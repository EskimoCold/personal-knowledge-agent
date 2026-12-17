import asyncio
import shutil
import subprocess
import sys
import wave
from pathlib import Path

import pytest

from app.notes.audio import MAX_AUDIO_BYTES, audio_format
from app.notes.models import NoteInput
from app.processing import transcription
from app.processing.exceptions import ProcessingError


@pytest.mark.parametrize(
    ("header", "demuxer"),
    [
        (b"OggS", "ogg"),
        (b"fLaC", "flac"),
        (b"\x1a\x45\xdf\xa3", "matroska"),
        (b"RIFF\x00\x00\x00\x00WAVE", "wav"),
        (b"\x00\x00\x00\x20ftypM4A ", "mov"),
        (b"ID3", "mp3"),
        (b"\xff\xfb\x90\x64", "mp3"),
    ],
)
def test_audio_input_uses_container_magic(header, demuxer):
    note = NoteInput.from_audio("  A recording  ", header)
    assert (note.kind, note.value, note.audio) == ("audio", "A recording", header)
    assert audio_format(header) == demuxer


def test_audio_input_rejects_empty_oversize_or_unsupported_uploads():
    with pytest.raises(ValueError, match="20 MiB"):
        NoteInput.from_audio("", b"")
    with pytest.raises(ValueError, match="20 MiB"):
        NoteInput.from_audio("", b"OggS".ljust(MAX_AUDIO_BYTES + 1, b"\x00"))
    with pytest.raises(ValueError, match="audio file"):
        NoteInput.from_audio("", b"#EXTM3U\nhttps://example.test/recording")


async def test_unconfigured_transcription_is_a_safe_error(monkeypatch):
    monkeypatch.delenv("WHISPER_MODEL_PATH", raising=False)
    with pytest.raises(ProcessingError, match="not configured"):
        await transcription.transcribe_audio(b"OggS")


@pytest.mark.parametrize("speech", ["Привет, мир!", ""])
async def test_local_transcript_is_read_and_private_files_are_removed(
    tmp_path, monkeypatch, speech
):
    model = tmp_path / "model.bin"
    model.touch()
    monkeypatch.setenv("WHISPER_MODEL_PATH", str(model))
    temporary_directory = None

    async def command(args, *, timeout, error, input_data=None):
        nonlocal temporary_directory
        if args[0] == "ffmpeg":
            assert input_data == b"OggS"
            assert args[args.index("-i") + 1] == "pipe:0"
            assert args[args.index("-protocol_whitelist") + 1] == "pipe"
            decoded_file = Path(args[-1])
            with wave.open(str(decoded_file), "wb") as wav:
                wav.setparams((1, 2, transcription.SAMPLE_RATE, 0, "NONE", ""))
                wav.writeframes(b"\x00\x00")
            return
        assert args[0] == "whisper-cli"
        assert args[args.index("--model") + 1] == str(model)
        assert args[args.index("--language") + 1] == "auto"
        assert "--no-gpu" in args
        assert input_data is None
        path = Path(args[args.index("--output-file") + 1]).with_suffix(".txt")
        temporary_directory = path.parent
        path.write_text(f" [BLANK_AUDIO] \n  {speech}\n", encoding="utf-8")

    monkeypatch.setattr(transcription, "_run_command", command)

    if speech:
        assert await transcription.transcribe_audio(b"OggS") == speech
    else:
        with pytest.raises(ProcessingError, match="No speech"):
            await transcription.transcribe_audio(b"OggS")
    assert temporary_directory is not None
    assert not temporary_directory.exists()


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="FFmpeg is unavailable")
async def test_decode_m4a_with_trailing_index_and_reject_long_audio(
    tmp_path, monkeypatch
):
    source = tmp_path / "voice.m4a"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=5",
            str(source),
        ],
        check=True,
    )
    audio = source.read_bytes()
    assert audio.index(b"mdat") < audio.index(b"moov")
    wav_path = tmp_path / "audio.wav"
    await transcription._decode_audio(audio, audio_format(audio), wav_path)
    transcription._check_duration(wav_path, "mov")
    with wave.open(str(wav_path), "rb") as wav:
        assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) == (
            1,
            2,
            16_000,
        )
        assert 79_000 < wav.getnframes() < 81_000

    limited_path = tmp_path / "limited.wav"
    monkeypatch.setattr(transcription, "MAX_AUDIO_SECONDS", 1)
    await transcription._decode_audio(audio, audio_format(audio), limited_path)
    with wave.open(str(limited_path), "rb") as wav:
        assert wav.getnframes() == 32_000
    with pytest.raises(ProcessingError, match="minutes long"):
        transcription._check_duration(limited_path, "mov")


def test_duration_padding_applies_only_to_lossy_frames(tmp_path, monkeypatch):
    monkeypatch.setattr(transcription, "MAX_AUDIO_SECONDS", 1)
    path = tmp_path / "padded.wav"
    with wave.open(str(path), "wb") as wav:
        wav.setparams((1, 2, transcription.SAMPLE_RATE, 0, "NONE", ""))
        wav.writeframes(bytes(2 * (transcription.SAMPLE_RATE + 122)))
    for demuxer in ("mp3", "mov"):
        transcription._check_duration(path, demuxer)
    with pytest.raises(ProcessingError, match="minutes long"):
        transcription._check_duration(path, "wav")


async def test_cancel_during_launch_kills_and_reaps_child(monkeypatch):
    create_child = asyncio.create_subprocess_exec
    child_started = asyncio.get_running_loop().create_future()
    release_handle = asyncio.Event()

    async def delayed_create(*args, **kwargs):
        child = await create_child(*args, **kwargs)
        child_started.set_result(child)
        await release_handle.wait()
        return child

    monkeypatch.setattr(asyncio, "create_subprocess_exec", delayed_create)
    command = (sys.executable, "-c", "import time; time.sleep(60)")
    task = asyncio.create_task(
        transcription._run_command(command, timeout=10, error="Test command failed.")
    )
    child = await asyncio.wait_for(child_started, 5)
    task.cancel()
    release_handle.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 5)
    assert child.returncode is not None


async def test_command_timeout_is_sanitized_and_reaps_child(monkeypatch):
    create_child = asyncio.create_subprocess_exec
    children = []

    async def capture_child(*args, **kwargs):
        child = await create_child(*args, **kwargs)
        children.append(child)
        return child

    monkeypatch.setattr(asyncio, "create_subprocess_exec", capture_child)
    command = (sys.executable, "-c", "import time; time.sleep(60)")
    with pytest.raises(ProcessingError, match="Local audio transcription timed out"):
        await transcription._run_command(
            command,
            timeout=0.25,
            error="Test command failed.",
            input_data=b"\0" * 250_000,
        )
    assert len(children) == 1
    assert children[0].returncode is not None
