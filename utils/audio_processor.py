import os
import shutil
from pathlib import Path

import yt_dlp
from pydub import AudioSegment


# --------------------------------------------------
# Configuration
# --------------------------------------------------

DOWNLOAD_DIR = Path("downloads")
DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)

CHUNK_MINUTES = 10
SAMPLE_RATE = 16000
CHANNELS = 1


# --------------------------------------------------
# Environment validation
# --------------------------------------------------

def check_audio_dependencies() -> None:
    """Check whether required system executables are available."""

    if not shutil.which("ffmpeg"):
        raise RuntimeError(
            "FFmpeg is not installed or not available in PATH. "
            "Install FFmpeg before processing audio."
        )

    if not shutil.which("ffprobe"):
        raise RuntimeError(
            "FFprobe is not installed or not available in PATH."
        )


# --------------------------------------------------
# YouTube audio downloader
# --------------------------------------------------

def download_youtube_audio(url: str) -> str:
    """Download YouTube audio and extract it as WAV."""

    check_audio_dependencies()

    if not url or not url.startswith(("http://", "https://")):
        raise ValueError("Please provide a valid video URL.")

    output_template = str(DOWNLOAD_DIR / "%(id)s.%(ext)s")

    ydl_opts = {
        "format": "bestaudio/best",
        "outtmpl": output_template,

        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "wav",
            }
        ],

        "quiet": True,
        "no_warnings": False,
        "noplaylist": True,

        # Enable Deno when available in the deployment environment.
        "js_runtimes": {
            "deno": {}
        },

        "socket_timeout": 30,
        "retries": 3,
        "fragment_retries": 3,
    }

    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=True)

            if not info:
                raise RuntimeError("Could not retrieve YouTube video information.")

            # Use the video ID to locate the extracted WAV.
            video_id = info.get("id")

            if not video_id:
                raise RuntimeError("Could not identify the downloaded video.")

            wav_path = DOWNLOAD_DIR / f"{video_id}.wav"

            if not wav_path.exists():
                raise FileNotFoundError(
                    f"Downloaded WAV file not found: {wav_path}"
                )

            return str(wav_path)

    except yt_dlp.utils.DownloadError as error:
        raise RuntimeError(
            f"YouTube download failed: {error}. "
            "Check yt-dlp, Deno, EJS and YouTube access."
        ) from error

    except Exception as error:
        raise RuntimeError(
            f"Unexpected error during YouTube download: {error}"
        ) from error


# --------------------------------------------------
# Audio conversion
# --------------------------------------------------

def convert_to_wav(input_path: str) -> str:
    """
    Convert audio/video into WAV format.

    Output:
    - WAV
    - Mono channel
    - 16 kHz sample rate
    """

    check_audio_dependencies()

    source = Path(input_path)

    if not source.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    output_path = source.with_name(
        f"{source.stem}_converted.wav"
    )

    try:
        audio = AudioSegment.from_file(str(source))

        audio = (
            audio
            .set_channels(CHANNELS)
            .set_frame_rate(SAMPLE_RATE)
        )

        audio.export(
            str(output_path),
            format="wav"
        )

        return str(output_path)

    except Exception as error:
        raise RuntimeError(
            f"Audio conversion failed: {error}"
        ) from error


# --------------------------------------------------
# Audio chunking
# --------------------------------------------------

def chunk_audio(
    wav_path: str,
    chunk_minutes: int = CHUNK_MINUTES
) -> list[str]:
    """Split WAV audio into smaller chunks."""

    source = Path(wav_path)

    if not source.exists():
        raise FileNotFoundError(f"WAV file not found: {wav_path}")

    if chunk_minutes <= 0:
        raise ValueError("Chunk duration must be greater than zero.")

    try:
        audio = AudioSegment.from_wav(str(source))

        chunk_ms = chunk_minutes * 60 * 1000
        chunks = []

        for index, start in enumerate(
            range(0, len(audio), chunk_ms)
        ):
            chunk = audio[start:start + chunk_ms]

            chunk_path = source.with_name(
                f"{source.stem}_chunk_{index}.wav"
            )

            chunk.export(
                str(chunk_path),
                format="wav"
            )

            chunks.append(str(chunk_path))

        if not chunks:
            raise RuntimeError("No audio chunks were generated.")

        return chunks

    except Exception as error:
        raise RuntimeError(
            f"Audio chunking failed: {error}"
        ) from error


# --------------------------------------------------
# Main processing pipeline
# --------------------------------------------------

def process_input(source: str) -> list[str]:
    """
    Process YouTube URLs or local audio/video files.

    Pipeline:
    Input -> WAV -> 16 kHz Mono -> Audio Chunks
    """

    if not source:
        raise ValueError("Please provide a video URL or file path.")

    if source.startswith(("http://", "https://")):

        print("Detected YouTube URL. Downloading audio...")

        downloaded_path = download_youtube_audio(source)

    else:

        print("Detected local file.")

        downloaded_path = source

    print("Converting audio to 16 kHz mono WAV...")

    wav_path = convert_to_wav(downloaded_path)

    print("Splitting audio into chunks...")

    chunks = chunk_audio(wav_path)

    print(f"Audio ready — {len(chunks)} chunk(s) created.")

    return chunks