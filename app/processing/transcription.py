import asyncio
import os
import wave
from contextlib import suppress
from pathlib import Path
from tempfile import TemporaryDirectory

from app.notes.audio import audio_format
from app.processing.exceptions import ProcessingError

MAX_AUDIO_SECONDS = 600
SAMPLE_RATE = 16_000
DECODE_TIMEOUT_SECONDS = 30
WHISPER_TIMEOUT_SECONDS = 300
PROCESS_EXIT_TIMEOUT_SECONDS = 5


async def transcribe_audio(audio: bytes) -> str:
    model_path = os.environ.get("WHISPER_MODEL_PATH", "").strip()
    if not model_path:
        raise ProcessingError("Local audio transcription is not configured.")
    try:
        demuxer = audio_format(audio)
    except ValueError as exc:
        raise ProcessingError(str(exc)) from None

    try:
        if not Path(model_path).is_file():
            raise ProcessingError("The local transcription model is unavailable.")
        with TemporaryDirectory(prefix="note-audio-") as directory:
            wav_path = Path(directory) / "audio.wav"
            output_path = Path(directory) / "transcript"
            await _decode_audio(audio, demuxer, wav_path)
            _check_duration(wav_path, demuxer)
            await _run_command(
                (
                    "whisper-cli",
                    "--model",
                    model_path,
                    "--file",
                    str(wav_path),
                    "--language",
                    "auto",
                    "--duration",
                    str(MAX_AUDIO_SECONDS * 1000),
                    "--no-gpu",
                    "--output-txt",
                    "--output-file",
                    str(output_path),
                ),
                timeout=WHISPER_TIMEOUT_SECONDS,
                error="Local audio transcription failed.",
            )
            output = output_path.with_suffix(".txt").read_text(encoding="utf-8")
            transcript = "\n".join(
                line.strip()
                for line in output.splitlines()
                if line.strip() not in {"", "[BLANK_AUDIO]"}
            )
    except (OSError, UnicodeError):
        raise ProcessingError("Local audio transcription failed.") from None
    if not transcript:
        raise ProcessingError("No speech was transcribed from this audio.")
    if "\0" in transcript:
        raise ProcessingError("Local audio transcription failed.")
    return transcript


async def _decode_audio(audio: bytes, demuxer: str, wav_path: Path) -> None:
    probe_seconds = MAX_AUDIO_SECONDS + 1
    wav_byte_limit = SAMPLE_RATE * 2 * probe_seconds + 4096
    input_options = ("-protocol_whitelist", "pipe", "-i", "pipe:0")
    if demuxer == "mov":
        # M4A can store its index after the audio and needs seekable input.
        input_options = (
            "-enable_drefs",
            "0",
            "-protocol_whitelist",
            "cache,pipe",
            "-read_ahead_limit",
            "-1",
            "-i",
            "cache:pipe:0",
        )
    await _run_command(
        (
            "ffmpeg",
            "-nostdin",
            "-xerror",
            "-max_alloc",
            "67108864",
            "-f",
            demuxer,
            *input_options,
            "-map",
            "0:a:0",
            "-map_metadata",
            "-1",
            "-af",
            "asetpts=N/SR/TB",
            "-ac",
            "1",
            "-ar",
            str(SAMPLE_RATE),
            "-c:a",
            "pcm_s16le",
            "-t",
            str(probe_seconds),
            "-fs",
            str(wav_byte_limit),
            "-f",
            "wav",
            str(wav_path),
        ),
        timeout=DECODE_TIMEOUT_SECONDS,
        error="Could not decode this audio.",
        input_data=audio,
    )


def _check_duration(wav_path: Path, demuxer: str) -> None:
    try:
        with wave.open(str(wav_path), "rb") as wav:
            frames = wav.getnframes()
    except (OSError, EOFError, wave.Error):
        raise ProcessingError("Could not decode this audio.") from None
    if not frames:
        raise ProcessingError("This audio has no samples.")
    # MP3 and AAC may include a partial final codec frame. Allow 50 ms for
    # padding while still limiting recognition to the configured duration.
    padding = SAMPLE_RATE // 20 if demuxer in {"mp3", "mov"} else 0
    if frames > MAX_AUDIO_SECONDS * SAMPLE_RATE + padding:
        raise ProcessingError("Upload audio up to 10 minutes long.")


async def _run_command(
    command: tuple[str, ...],
    *,
    timeout: float,
    error: str,
    input_data: bytes | None = None,
) -> None:
    starting = asyncio.create_task(
        asyncio.create_subprocess_exec(
            *command,
            stdin=asyncio.subprocess.PIPE
            if input_data is not None
            else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
    )
    process = None
    try:
        async with asyncio.timeout(timeout):
            process = await asyncio.shield(starting)
            await process.communicate(input_data)
    except TimeoutError:
        raise ProcessingError("Local audio transcription timed out.") from None
    except OSError:
        raise ProcessingError("Local audio transcription is unavailable.") from None
    finally:
        if process is None or process.returncode is None:
            # Cancellation can arrive before the child handle reaches its caller.
            cleanup = asyncio.create_task(_kill_and_reap(starting))
            with suppress(TimeoutError):
                await asyncio.wait_for(
                    asyncio.shield(cleanup), PROCESS_EXIT_TIMEOUT_SECONDS
                )
    if process.returncode:
        raise ProcessingError(error)


async def _kill_and_reap(starting: asyncio.Task[asyncio.subprocess.Process]) -> None:
    try:
        process = await starting
    except OSError:
        return
    if process.returncode is None:
        with suppress(ProcessLookupError):
            process.kill()
    if process.stdin is not None:
        process.stdin.close()
    await process.wait()
