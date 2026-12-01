"""Audio and video content for oracle prompts.

Audio: the `input_audio` content part of OpenAI chat (the model must accept audio; it was
chosen before the first paid run, see docs/PREREGISTRATION.md).
Video: N evenly spaced frames extracted with ffmpeg, sent as ordered image parts, as for
the CLEVR images.
"""

import base64
import functools
import io
import subprocess
import tempfile
from pathlib import Path

N_FRAMES = 8
FRAME_MAX_SIDE = 256


def audio_part(path_or_bytes, fmt: str = "wav") -> dict:
    """Return the `input_audio` content part for an audio file or for audio bytes.

    Args:
        path_or_bytes: Path of the audio file, or its content as bytes.
        fmt: Audio format declared in the part.
    """
    if isinstance(path_or_bytes, (str, Path)):
        data = Path(path_or_bytes).read_bytes()
    else:
        data = path_or_bytes
    return {
        "type": "input_audio",
        "input_audio": {"data": base64.b64encode(data).decode(), "format": fmt},
    }


def wav_bytes_from_array(audio, sr: int) -> bytes:
    """Encode an array of audio samples as WAV bytes at sample rate `sr`."""
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, audio, sr, format="WAV")
    return buf.getvalue()


@functools.lru_cache(maxsize=2048)
def video_frame_parts(path: str, n_frames: int = N_FRAMES) -> tuple:
    """Extract n evenly spaced frames of a video as base64 PNG image parts (cached).

    Each frame is scaled down so that neither side exceeds `FRAME_MAX_SIDE` pixels.
    """
    from PIL import Image

    with tempfile.TemporaryDirectory() as td:
        # The thumbnail filter picks frames spread over the clip, and -frames:v stops after n.
        subprocess.run(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-i",
                path,
                "-vf",
                f"thumbnail,scale='min({FRAME_MAX_SIDE},iw)':-2",
                "-frames:v",
                str(n_frames),
                "-vsync",
                "vfr",
                str(Path(td) / "f_%02d.png"),
            ],
            check=True,
        )
        parts = []
        for p in sorted(Path(td).glob("f_*.png")):
            img = Image.open(p).convert("RGB")
            img.thumbnail((FRAME_MAX_SIDE, FRAME_MAX_SIDE))
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            b64 = base64.b64encode(buf.getvalue()).decode()
            parts.append(
                {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}
            )
    return tuple(parts)


def video_content(path: str, n_frames: int = N_FRAMES) -> list:
    """Return the content parts of a video: a text part announcing the frames, then the frames."""
    parts = [{"type": "text", "text": f"Video ({n_frames} frames, in order):"}]
    parts.extend(video_frame_parts(path, n_frames))
    return parts
