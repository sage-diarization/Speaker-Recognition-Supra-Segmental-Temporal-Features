"""Cuts the ALLSSTAR English recordings (SpeechBox download archives) into 16 kHz utterance files.

ALLSSTAR (Bradlow, Northwestern; CC BY 4.0) has one long recording per talker and task, with a
TextGrid whose first tier holds one interval per sentence or utterance. Output, under <dest>:
  <talker>/<utt>.wav and manifest.csv (talker, sex, l1, utt, kind, task, text, duration)
  - kind "test":   sentences of the shared read passages DHR and LPP, id = task + index of the text
                   in the sorted list of that task's texts, so the same id means the same sentence
                   for every talker (what the prosody transplant needs);
  - kind "probe":  the shared HINT sentences (HT1, HT2), to train the prosody probes;
  - kind "enroll": 5-8 s chunks of the talker's own spontaneous picture descriptions (ST1, ST2),
                   consecutive utterances merged across pauses shorter than 1 s.
Usage: python slurm/prepare_allsstar.py <dest> <archive.zip> [<archive.zip> ...]
"""

import csv
import io
import re
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

import soundfile as sf
import torch
import torchaudio
from praatio import textgrid

SR = 16000
TEST_TASKS, PROBE_TASKS, ENROLL_TASKS = ("DHR", "LPP"), ("HT1", "HT2"), ("ST1", "ST2")
NAME = re.compile(r"(ALL_\d+_([MF])_([A-Z]+))_ENG_([A-Z0-9]+)\.(wav|TextGrid)$")


def norm(text):
    return re.sub(r"[^a-z' ]", "", text.lower()).split()


def read_tiers(data, path):
    tmp = path.with_suffix(".TextGrid")
    tmp.write_bytes(data)
    tg = textgrid.openTextgrid(str(tmp), includeEmptyIntervals=False, duplicateNamesMode="rename")
    tmp.unlink()
    return [(e.start, e.end, e.label) for e in tg.getTier(tg.tierNames[0]).entries if e.label.strip()]


def to_16k(data):
    x, sr = sf.read(io.BytesIO(data), dtype="float32")
    if x.ndim > 1:
        x = x.mean(axis=1)
    return torchaudio.functional.resample(torch.from_numpy(x), sr, SR).numpy() if sr != SR else x


def main(dest, archives):
    dest.mkdir(parents=True, exist_ok=True)
    files = defaultdict(dict)  # (talker, sex, l1, task) -> {ext: (zip path, member)}
    for archive in archives:
        with zipfile.ZipFile(archive) as z:
            for name in z.namelist():
                m = NAME.search(name)
                if m and m.group(4) in TEST_TASKS + PROBE_TASKS + ENROLL_TASKS:
                    files[m.group(1, 2, 3, 4)][m.group(5)] = (archive, name)
    # Canonical sentence ids of the shared tasks: index of the normalized text among all talkers' texts.
    texts = defaultdict(set)
    tiers = {}
    for key, f in files.items():
        if "TextGrid" in f:
            with zipfile.ZipFile(f["TextGrid"][0]) as z:
                tiers[key] = read_tiers(z.read(f["TextGrid"][1]), dest / "tmp")
            if key[3] in TEST_TASKS + PROBE_TASKS:
                texts[key[3]].update(" ".join(norm(t)) for _, _, t in tiers[key])
    # Keep only texts that most talkers share (drops misread or mis-segmented variants).
    count = defaultdict(int)
    for key, iv in tiers.items():
        if key[3] in TEST_TASKS + PROBE_TASKS:
            for t in {" ".join(norm(t)) for _, _, t in iv}:
                count[(key[3], t)] += 1
    canon = {task: sorted(t for t in texts[task] if count[(task, t)] >= 50) for task in TEST_TASKS + PROBE_TASKS}
    rows = []
    for (talker, sex, l1, task), f in sorted(files.items()):
        if "wav" not in f or (talker, sex, l1, task) not in tiers:
            continue
        with zipfile.ZipFile(f["wav"][0]) as z:
            x = to_16k(z.read(f["wav"][1]))
        (dest / talker).mkdir(exist_ok=True)
        iv = tiers[(talker, sex, l1, task)]
        if task in ENROLL_TASKS:
            chunks, cur = [], None
            for s, e, _ in iv:
                if cur and s - cur[1] < 1.0 and e - cur[0] <= 8.0:
                    cur = (cur[0], e)
                else:
                    if cur and cur[1] - cur[0] >= 5.0:
                        chunks.append(cur)
                    cur = (s, e)
            if cur and cur[1] - cur[0] >= 5.0:
                chunks.append(cur)
            segs = [(f"{task.lower()}_{i:02d}", s, e, "") for i, (s, e) in enumerate(chunks)]
            kind = "enroll"
        else:
            segs = []
            for s, e, t in iv:
                t = " ".join(norm(t))
                if t in canon[task]:
                    segs.append((f"{task.lower()}_{canon[task].index(t):02d}", s, e, t))
            kind = "test" if task in TEST_TASKS else "probe"
        for utt, s, e, t in segs:
            a, b = max(0, int((s - 0.05) * SR)), min(len(x), int((e + 0.05) * SR))
            sf.write(dest / talker / f"{utt}.wav", x[a:b], SR, subtype="PCM_16")
            rows.append(dict(talker=talker, sex=sex, l1=l1, utt=utt, kind=kind, task=task, text=t,
                             duration=round((b - a) / SR, 3)))
        print(talker, task, len(segs), flush=True)
    with open(dest / "manifest.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} utterances of {len({r['talker'] for r in rows})} talkers to {dest}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), [Path(a) for a in sys.argv[2:]])
