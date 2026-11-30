"""Unpacks only the audio of an L2-ARCTIC release archive to <dest>/<speaker>/wav/*.wav.

Handles the release zip (one zip per speaker) as well as a zip of <speaker>/wav/ folders, e.g. the
16 kHz copy of the arctic_a sentences that the cluster runs use (~/datasets/l2arctic_a_16k.zip).
Usage: python slurm/stage_l2arctic.py <l2arctic_release_vX.zip> <dest>
"""

import io
import sys
import zipfile
from pathlib import Path, PurePosixPath


def extract_wavs(archive, dest):
    n = 0
    for name in archive.namelist():
        path = PurePosixPath(name)
        if path.name == "suitcase_corpus.zip":  # unscripted speech, not parallel: not used
            continue
        if path.suffix.lower() == ".zip":
            with zipfile.ZipFile(io.BytesIO(archive.read(name))) as inner:
                n += extract_wavs(inner, dest)
        elif path.suffix.lower() == ".wav" and len(path.parts) >= 3 and path.parts[-2] == "wav":
            target = dest / path.parts[-3] / "wav" / path.name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.read(name))
            n += 1
    return n


if __name__ == "__main__":
    src, dest = Path(sys.argv[1]), Path(sys.argv[2])
    with zipfile.ZipFile(src) as archive:
        count = extract_wavs(archive, dest)
    speakers = sorted(p.parent.name for p in dest.glob("*/wav"))
    print(f"staged {count} wav files of {len(speakers)} speakers to {dest}: {' '.join(speakers)}")
