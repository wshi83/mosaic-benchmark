"""Convert extracted audio to mono 16-bit PCM WAV at 16 kHz.

The OpenAI input_audio part rejects encodings such as the 24-bit and multichannel WAVs that
UrbanSound8K ships. Rewrites, in place, the .wav files of the named directories under
data/processed/ext/ (default: speech_commands_audio, urbansound8k_audio and cremad_audio);
files already in that form are skipped. It needs `soundfile` and, for resampling, `librosa`.

Usage:
    python -m mosaic.data.audio_standardize [directories...]
"""

import sys
from pathlib import Path

import numpy as np
import soundfile as sf

PROC = Path(__file__).resolve().parents[2] / "data" / "processed" / "ext"


TARGET_SR = 16000


def standardize(path: Path) -> bool:
    """Rewrite a WAV file in place as mono 16-bit PCM at 16 kHz unless it already has that form.

    Returns:
        True if the file was rewritten, False if it was left as it is.
    """
    info = sf.info(str(path))
    ok = (
        info.channels == 1
        and info.subtype == "PCM_16"
        and info.samplerate == TARGET_SR
        and info.frames > 0
    )
    if ok:
        return False
    audio, sr = sf.read(str(path), always_2d=True)
    audio = audio.mean(axis=1)  # downmix to mono
    if len(audio) == 0:
        audio = np.zeros(TARGET_SR // 10)  # 0.1 s of silence as a placeholder
        sr = TARGET_SR
    if sr != TARGET_SR:
        import librosa

        audio = librosa.resample(audio, orig_sr=sr, target_sr=TARGET_SR)
    sf.write(str(path), np.clip(audio, -1, 1), TARGET_SR, subtype="PCM_16")
    return True


def main():
    """Standardize every .wav file of the directories named on the command line."""
    dirs = sys.argv[1:] or ["speech_commands_audio", "urbansound8k_audio", "cremad_audio"]
    for d in dirs:
        files = sorted((PROC / d).glob("*.wav"))
        fixed = 0
        for i, p in enumerate(files):
            try:
                fixed += standardize(p)
            except Exception as e:
                print(f"[FAIL] {p}: {e}", flush=True)
            if i % 10000 == 0:
                print(f"[{d}] {i}/{len(files)} (fixed {fixed})", flush=True)
        print(f"[done] {d}: fixed {fixed}/{len(files)}", flush=True)


if __name__ == "__main__":
    main()
