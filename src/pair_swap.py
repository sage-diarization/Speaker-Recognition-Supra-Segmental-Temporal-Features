"""Pair-swap test of supra-segmental temporal information (SST) use, for one
pretrained speaker-verification model on a VoxCeleb1 trial list.

The method, its checks and the reasoning behind it are in
doc/sst-pair-swap-test-plan.ipynb; this module is the same procedure for the
full trial lists. Every trial utterance's central crop is embedded in 10
conditions (OS; PS, BS and BS' for every block size) by three systems:

- the model under test,
- a hand-built prosody system (positive control: its speaker information is
  in the temporal arrangement of energy, voicing and pitch contours),
- the mean/std of the fbank frames (negative control: order-free).

Usage: python -m src.pair_swap configs/pair-swap.yaml
Writes embeddings, scores and result tables to $OUTPUT_DIR (default ./pair-swap-output).
"""

import json
import os
import sys
import time
import zlib
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import yaml

from .data.features import compute_w2vbert_features, compute_wespeaker_fbank
from .models.common import resolve_checkpoint
from .models.pretrained_wespeaker import WeSpeakerResNet34

SR = 16000


def report(obj):
    print("::orx::", json.dumps(obj), flush=True)


# --- manipulation (identical to the notebook's) ---------------------------------

def central_crop(w, crop_s, fade_s):
    n, m = round(crop_s * SR), round(fade_s * SR / 2)
    if len(w) < n + 2 * m:
        raise ValueError(f"utterance of {len(w) / SR:.2f} s is shorter than the crop")
    s = (len(w) - n) // 2
    return w[s - m: s + n + m]


def arrange(x, b_s, order, fade_s):
    m, b = round(fade_s * SR / 2), round(b_s * SR)
    n = (len(x) - 2 * m) // b
    assert n * b == len(x) - 2 * m and sorted(order) == list(range(n))
    fade_in = 0.5 - 0.5 * np.cos(np.pi * (np.arange(2 * m) + 0.5) / (2 * m))
    out = np.zeros(n * b + 2 * m, dtype=x.dtype)
    for k, i in enumerate(order):
        block = x[i * b: (i + 1) * b + 2 * m].copy()
        if k > 0:
            block[:2 * m] *= fade_in
        if k < n - 1:
            block[-2 * m:] *= 1 - fade_in
        out[k * b: (k + 1) * b + 2 * m] += block
    return out[m:-m]


def jumps(order):
    return np.array([j - i - 1 for i, j in zip(order, order[1:])])


def pair_swap(n):
    order = [i for k in range(0, n - 1, 2) for i in (k + 1, k)]
    return order + ([n - 1] if n % 2 else [])


def block_shuffle(n, rng, min_jump=2):
    while True:
        order = rng.permutation(n)
        if np.all(np.abs(jumps(order)) >= min_jump):
            return [int(i) for i in order]


def conditions(cfg):
    """The test conditions: cfg["conditions"] if given, else OS and PS/BS/BS' for every block size."""
    if cfg.get("conditions"):
        return list(cfg["conditions"])
    return ["OS"] + [f"{kind}{b}" for b in cfg["blocks_ms"] for kind in ("PS", "BS", "BS'")]


def split_condition(cond):
    kind = cond.rstrip("0123456789")
    return kind, int(cond[len(kind):])


def join_matrices(x, b_ms, fade_s, offset=2):
    """Roughness of every possible join (block i followed by block j) of the
    crop x: the log-mel distance and the log-energy jump between the frame
    `offset` frames (10 ms each) before block i's end and the one after block
    j's start -- the measure of the notebook's join check (section 8)."""
    import torchaudio.compliance.kaldi as kaldi
    m = round(fade_s * SR / 2)
    F = kaldi.fbank(torch.from_numpy(np.ascontiguousarray(x[m:-m]))[None] * 32768, num_mel_bins=80, dither=0.0,
                    window_type="hamming").numpy()
    B = b_ms // 10
    n = len(x[m:-m]) // round(b_ms * SR / 1000)
    end = F[[min((i + 1) * B - offset, len(F) - 1) for i in range(n)]]
    start = F[[i * B + offset - 1 for i in range(n)]]
    R = np.linalg.norm(end[:, None] - start[None], axis=-1)
    energy = lambda frames: np.log(np.exp(frames).sum(1))
    E = np.abs(energy(end)[:, None] - energy(start)[None])
    return R, E


def roughness_matched_shuffle(n, rng, R, E, min_jump=4, iters=4000):
    """A random block order whose joins are, on average, as rough as PS's:
    start from a random order whose neighbours are at least `min_jump` blocks
    apart (so smooth joins can't come from blocks that were close in time,
    which would restore order), then swap pairs of blocks while that lowers
    the squared relative differences of the mean spectral and loudness join
    roughness to PS's."""
    ps = np.array(pair_swap(n))
    target_r, target_e = R[ps[:-1], ps[1:]].mean(), E[ps[:-1], ps[1:]].mean()
    cost = lambda o: (R[o[:-1], o[1:]].mean() / target_r - 1) ** 2 + (E[o[:-1], o[1:]].mean() / target_e - 1) ** 2
    order = np.array(block_shuffle(n, rng, min_jump))
    c = cost(order)
    for _ in range(iters):
        i, j = rng.choice(n, 2, replace=False)
        cand = order.copy()
        cand[i], cand[j] = cand[j], cand[i]
        if np.any(np.abs(jumps(cand)) < min_jump):
            continue
        c2 = cost(cand)
        if c2 <= c:
            order, c = cand, c2
        if c < 1e-4:
            break
    return [int(v) for v in order]


SHUFFLE_SEEDS = {"BS": 0, "BS'": 1, "RM": 2, "RM'": 3}


def condition_input(x, utt, cond, crop_s, fade_s):
    m = round(fade_s * SR / 2)
    if cond == "OS":
        return x[m:-m]
    kind, b_ms = split_condition(cond)
    n = round(crop_s * 1000 / b_ms)
    assert n * b_ms == round(crop_s * 1000)
    rng = np.random.default_rng([zlib.crc32(utt.encode()), SHUFFLE_SEEDS.get(kind, 0)])
    if kind == "PS":
        order = pair_swap(n)
    elif kind in ("BS", "BS'"):
        order = block_shuffle(n, rng)
    elif kind in ("RM", "RM'"):
        order = roughness_matched_shuffle(n, rng, *join_matrices(x, b_ms, fade_s))
    else:
        raise ValueError(cond)
    return arrange(x, b_ms / 1000, order, fade_s)


# --- feature domain (doc/sst-pair-swap-feature-domain-w2vbert.ipynb) -------------
# Blocks of w2v-BERT 2.0's own log-mel frames (10 ms hop, 25 ms window) are permuted before the
# feature extractor's per-mel-bin normalization and 2-frame stacking, so every model frame of a
# condition is one of OS's: the joins add no new frames.

LOGMEL_WIN, LOGMEL_HOP = 400, 160


def feature_crop(w, crop_s):
    """The central crop that gives exactly crop_s * 100 log-mel frames."""
    n = round(crop_s * SR) + LOGMEL_WIN - LOGMEL_HOP
    if len(w) < n:
        raise ValueError(f"utterance of {len(w) / SR:.2f} s is shorter than the crop")
    s = (len(w) - n) // 2
    return w[s: s + n]


_FE = None


def raw_logmel(x):
    """(frames, 80): the extractor's own log-mel, before normalization and stacking."""
    global _FE
    if _FE is None:
        from .data.features import _w2vbert_feature_extractor
        _FE = _w2vbert_feature_extractor()
    return _FE._extract_fbank_features(x)


def logmel_model_input(L):
    """(frames / 2, 160): normalized per mel bin over the utterance (as SeamlessM4TFeatureExtractor does), two frames stacked."""
    Z = (L - L.mean(0)) / np.sqrt(L.var(0, ddof=1) + 1e-7)
    return Z.reshape(len(Z) // 2, 2 * Z.shape[1])


def condition_logmel(L, utt, cond, crop_s):
    """The log-mel frames L rearranged for a condition, with the waveform plan's block orders and seeds."""
    if cond == "OS":
        return L
    kind, b_ms = split_condition(cond)
    n = round(crop_s * 1000 / b_ms)
    assert n * b_ms == round(crop_s * 1000) and b_ms % 20 == 0, "blocks must be whole model frames"
    if kind == "PS":
        order = pair_swap(n)
    elif kind in ("BS", "BS'"):
        order = block_shuffle(n, np.random.default_rng([zlib.crc32(utt.encode()), SHUFFLE_SEEDS[kind]]))
    else:
        raise ValueError(f"{cond}: the feature domain has OS, PS, BS and BS' only")
    f = b_ms // 10
    return np.concatenate([L[i * f: (i + 1) * f] for i in order])


def contour_features(L):
    """Positive control in the feature domain: 13 features that exist only in the arrangement of the
    log-mel frames (modulation spectra 0.25-4 Hz of the energy and spectral-centroid contours, their
    slopes, energy autocorrelation at 250/500/1000 ms)."""
    p = np.exp(L - L.max())
    energy = np.log(p.sum(1) + 1e-10)
    centroid = (p * np.arange(L.shape[1])).sum(1) / (p.sum(1) + 1e-10)

    def bands(x, fs=100, edges=((0.25, 0.5), (0.5, 1), (1, 2), (2, 4))):
        s = np.abs(np.fft.rfft((x - x.mean()) * np.hanning(len(x)), 4096)) ** 2
        f = np.fft.rfftfreq(4096, 1 / fs)
        total = s[(f >= 0.25) & (f < 8)].sum() + 1e-10
        return [s[(f >= a) & (f < c)].sum() / total for a, c in edges]

    t = np.arange(len(L))
    slope = lambda x: np.polyfit(t, x, 1)[0] * len(L) / (x.std() + 1e-6)
    ez = (energy - energy.mean()) / (energy.std() + 1e-6)
    return np.array(bands(energy) + bands(centroid) + [slope(energy), slope(centroid)]
                    + [np.mean(ez[l:] * ez[:-l]) for l in (25, 50, 100)], dtype=np.float32)


# --- positive control: order-dependent prosody features -------------------------

def prosody_features(y, hop=160, win=640):
    """17 features that exist only in the temporal arrangement: modulation
    spectra (0.25-4 Hz) of the energy, voicing and pitch contours, pitch and
    energy slopes, and energy autocorrelation at 250/500/1000 ms."""
    n = (len(y) - win) // hop + 1
    frames = np.lib.stride_tricks.sliding_window_view(y, win)[::hop][:n] * np.hanning(win)
    energy = 10 * np.log10((frames ** 2).mean(1) + 1e-10)
    ac = np.fft.irfft(np.abs(np.fft.rfft(frames, 2 * win)) ** 2)[:, :win]
    ac = ac / (ac[:, :1] + 1e-10)
    lo, hi = SR // 400, SR // 60
    lag = lo + np.argmax(ac[:, lo:hi], 1)
    voiced = (ac[np.arange(n), lag] > 0.45) & (energy > np.percentile(energy, 30))
    pitch = 12 * np.log2(SR / lag / 100.0)
    idx = np.flatnonzero(voiced)
    pitch = np.interp(np.arange(n), idx, pitch[idx]) if len(idx) > 5 else np.zeros(n)

    def bands(x, fs=100, edges=((0.25, 0.5), (0.5, 1), (1, 2), (2, 4))):
        p = np.abs(np.fft.rfft((x - x.mean()) * np.hanning(len(x)), 4096)) ** 2
        f = np.fft.rfftfreq(4096, 1 / fs)
        total = p[(f >= 0.25) & (f < 8)].sum() + 1e-10
        return [p[(f >= a) & (f < c)].sum() / total for a, c in edges]

    t = np.arange(n)
    slope = lambda x: np.polyfit(t, x, 1)[0] * n / (x.std() + 1e-6)
    ez = (energy - energy.mean()) / (energy.std() + 1e-6)
    return np.array(bands(energy) + bands(voiced.astype(float)) + bands(pitch)
                    + [slope(pitch), slope(energy)] + [np.mean(ez[l:] * ez[:-l]) for l in (25, 50, 100)],
                    dtype=np.float32)


# --- models ---------------------------------------------------------------------

def build_model(name):
    if name == "resnet34":
        model = WeSpeakerResNet34()
        state = torch.load(resolve_checkpoint("Wespeaker/wespeaker-voxceleb-resnet34-LM:avg_model"), map_location="cpu")
        model.load_state_dict({k: v for k, v in state.items() if not k.startswith("projection.")})
    elif name == "w2vbert":
        from .models.pretrained_w2vbert import build_w2vbert_sv
        model = build_w2vbert_sv(NS(w2vbert=NS(pretrained="facebook/w2v-bert-2.0"), pretrained=NS(
            checkpoint="zl389/w2v-bert-2.0_SV:Adapter_MFA_voxceleb2/s3/adapter_mfa_vox2_s3_0.18.pth")))
    elif name == "wavlm":
        model = build_wavlm_ecapa_from_hub()
    else:
        raise ValueError(name)
    return model.requires_grad_(False).eval()


WAVLM_REPO = "prj-beatrice/unispeech-wavlm-large-ecapa-tdnn-torch-native"
WAVLM_REVISION = "13ad4fcc740cbd47992bcc2aaa59186d4072b7c9"


class WavLMWaveform(torch.nn.Module):
    """WavLM Large + ECAPA-TDNN on a waveform: the utterance layer-normalized
    as a whole (WavLM Large's cfg.normalize), WavLM's convolutional feature
    encoder, then the repo's WavLMECAPA (src/models/pretrained_wavlm.py)."""

    def __init__(self, feature_extractor, head):
        super().__init__()
        self.feature_extractor, self.head = feature_extractor, head

    def forward(self, x):
        # x: (batch, 1, samples)
        x = x.squeeze(1)
        x = torch.nn.functional.layer_norm(x, x.shape[-1:])
        frames = self.feature_extractor(x).transpose(1, 2)  # (batch, frames, 512)
        return self.head(frames[:, None])


def build_wavlm_ecapa_from_hub():
    """UniSpeech's WavLM Large + ECAPA-TDNN speaker-verification checkpoint
    (Chen et al. 2022, fine-tuned on VoxCeleb2; 1.154% EER on VoxCeleb1-H),
    from its Hugging Face re-upload. Only the weights (safetensors, pure data)
    are downloaded; they are loaded into the repo's own modules, so no code
    from the Hub is run. The upload's architecture is microsoft/wavlm-large's."""
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from transformers import WavLMConfig, WavLMModel
    from .models.pretrained_wavlm import WAVLM_CONFIG, WavLMECAPA

    state = load_file(hf_hub_download(WAVLM_REPO, "model.safetensors", revision=WAVLM_REVISION))
    wavlm = WavLMModel(WavLMConfig.from_pretrained(WAVLM_CONFIG))
    wavlm.load_state_dict({k[len("wavlm."):]: v for k, v in state.items() if k.startswith("wavlm.")})  # strict
    head = WavLMECAPA(wavlm)
    head_state = {"feature_weight": state["feature_weight"],
                  **{k[len("ecapa."):]: v for k, v in state.items() if k.startswith("ecapa.")}}
    missing, unexpected = head.load_state_dict(head_state, strict=False)
    missing = [k for k in missing if not k.startswith(("feature_projection.", "encoder."))]  # loaded with wavlm
    other = [k for k in state if not k.startswith(("wavlm.", "ecapa.")) and k != "feature_weight"]
    if missing or unexpected or other:
        raise ValueError(f"WavLM checkpoint doesn't match: missing {missing}, unexpected {unexpected}, other {other}")
    return WavLMWaveform(wavlm.feature_extractor, head)


def featurize(model_name, y):
    # Module-level (not a lambda): DataLoader workers are started with forkserver and pickle the dataset.
    if model_name == "resnet34":
        return compute_wespeaker_fbank(y, NS(sample_rate=SR))
    if model_name == "wavlm":
        return y  # the waveform: WavLMWaveform normalizes it itself
    return compute_w2vbert_features(y, NS(sample_rate=SR))


def collate(batch):
    return batch


class Utterances(torch.utils.data.Dataset):
    def __init__(self, utts, cfg):
        self.utts, self.cfg = utts, cfg
        self.conds = conditions(cfg)

    def __len__(self):
        return len(self.utts)

    def __getitem__(self, i):
        utt = self.utts[i]
        w, sr = sf.read(self.cfg["vox1"] / "wav" / utt, dtype="float32")
        assert sr == SR
        feats, bag, pros = [], [], []
        if self.cfg.get("domain", "waveform") == "features":
            L = raw_logmel(feature_crop(w, self.cfg["crop_s"]))
            for cond in self.conds:
                Lc = condition_logmel(L, utt, cond, self.cfg["crop_s"])
                X = logmel_model_input(Lc).astype(np.float32)
                feats.append(X)
                bag.append(np.concatenate([X.mean(0), X.std(0)]))   # the model's own frames: identical in every condition
                pros.append(contour_features(Lc))
            return i, np.stack(feats), np.stack(bag), np.stack(pros)
        x = central_crop(w, self.cfg["crop_s"], self.cfg["fade_s"])
        for cond in self.conds:
            y = condition_input(x, utt, cond, self.cfg["crop_s"], self.cfg["fade_s"])
            f = featurize(self.cfg["model"], y)
            fb = compute_wespeaker_fbank(y, NS(sample_rate=SR)) if self.cfg["model"] != "resnet34" else f
            feats.append(np.asarray(f, dtype=np.float32))
            bag.append(np.concatenate([fb.mean(0), fb.std(0)]).astype(np.float32))
            pros.append(prosody_features(y))
        # numpy, not torch tensors: tensors leave the worker through shared memory with one file descriptor each,
        # which can exhaust the descriptors ("received 0 items of ancdata"); arrays are pickled through the pipe.
        return i, np.stack(feats), np.stack(bag), np.stack(pros)


def embed(cfg, utts):
    model = build_model(cfg["model"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    fp16 = device == "cuda" and torch.cuda.get_device_capability()[0] >= 7   # P40 (sm_61) is slow in FP16: FP32 there
    print(f"device {device}{' ' + torch.cuda.get_device_name() if device == 'cuda' else ''}, FP16 {fp16}", flush=True)
    data = torch.utils.data.DataLoader(Utterances(utts, cfg), batch_size=cfg["batch_size"],
                                       num_workers=cfg["num_workers"], collate_fn=collate)
    n_cond = len(conditions(cfg))
    out = {"model": None, "bag of frames (- control)": None, "prosody (+ control)": None}
    t0, done = time.time(), 0
    report({"phase": "embed", "step": 0, "of": len(utts), "unit": "utterances"})
    for batch in data:
        idx = [b[0] for b in batch]
        x = torch.from_numpy(np.concatenate([b[1] for b in batch])).to(device)  # (batch * n_cond, frames, dims)
        with torch.no_grad(), torch.autocast(device, dtype=torch.float16, enabled=fp16):
            e = model(x[:, None]).backend.float().cpu().numpy().reshape(len(batch), n_cond, -1)
        for name, part in (("model", e), ("bag of frames (- control)", np.stack([b[2] for b in batch])),
                           ("prosody (+ control)", np.stack([b[3] for b in batch]))):
            if out[name] is None:
                out[name] = np.zeros((len(utts), n_cond, part.shape[-1]), dtype=np.float32)
            out[name][idx] = part
        done += len(batch)
        report({"step": done, "t": time.time() - t0})
    return out


# --- statistics -----------------------------------------------------------------

def eer_curve(scores, labels):
    order = np.argsort(scores, kind="stable")
    return order, labels[order]


def weighted_eer(order_labels, weights_sorted):
    tar = weights_sorted * order_labels
    non = weights_sorted * (1 - order_labels)
    frr = np.cumsum(tar) / tar.sum()          # targets at or below the threshold
    far = 1 - np.cumsum(non) / non.sum()      # non-targets above it
    k = np.argmin(np.abs(frr - far))
    return (frr[k] + far[k]) / 2


def decide(lo95, lo90, hi90, delta, placebo, margin):
    """The four outcomes of the plan notebook's section 10."""
    detected = lo95 > 0 and abs(delta) > abs(placebo)
    equivalent = -margin < lo90 and hi90 < margin
    if detected:
        return "detectable but negligible" if equivalent else "relevant SST use"
    return "no relevant SST use" if equivalent else "inconclusive"


def shuffle_pairs(conds):
    """(block size, shuffle kind) for every shuffle that has its PS, its second seed and OS among the conditions."""
    out = []
    for c in conds:
        kind, b = split_condition(c) if c != "OS" else (None, None)
        if kind in ("BS", "RM") and f"PS{b}" in conds and f"{kind}'{b}" in conds:
            out.append((b, kind))
    return out


def analyse(name, scores, labels, speakers, n_boot, margin_rel):
    conds = list(scores)
    curves = {c: eer_curve(scores[c], labels) for c in conds}
    ones = np.ones(len(labels))
    point = {c: weighted_eer(curves[c][1], ones[curves[c][0]]) for c in conds}
    uniq, inv = np.unique(speakers, return_inverse=True)
    boot = {c: np.empty(n_boot) for c in conds}
    rng = np.random.default_rng(0)
    for r in range(n_boot):
        w = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))[inv].astype(float)
        for c in conds:
            boot[c][r] = weighted_eer(curves[c][1], w[curves[c][0]])
    rows = []
    for b, kind in shuffle_pairs(conds):
        ps, bs, bs2 = f"PS{b}", f"{kind}{b}", f"{kind}'{b}"
        d = point[bs] - point[ps]
        db, pb = boot[bs] - boot[ps], boot[bs2] - boot[bs]
        lo95, hi95 = np.percentile(db, [2.5, 97.5])
        lo90, hi90 = np.percentile(db, [5, 95])
        margin = margin_rel * point[ps]
        verdict = decide(lo95, lo90, hi90, d, point[bs2] - point[bs], margin)
        rows.append({"system": name, "b_ms": b, "shuffle": kind, "eer_os": 100 * point["OS"], "eer_ps": 100 * point[ps],
                     "eer_bs": 100 * point[bs], "delta": 100 * d, "delta_lo95": 100 * lo95, "delta_hi95": 100 * hi95,
                     "delta_lo90": 100 * lo90, "delta_hi90": 100 * hi90, "margin": 100 * margin,
                     "delta_headroom": d / (0.5 - point[ps]),
                     "a_ps_os": 100 * (point[ps] - point["OS"]), "placebo": 100 * (point[bs2] - point[bs]),
                     "placebo_lo95": 100 * np.percentile(pb, 2.5), "placebo_hi95": 100 * np.percentile(pb, 97.5),
                     "mde": 100 * (hi95 - lo95) / 2, "verdict": verdict})
    return rows


def main(config_path):
    cfg = yaml.safe_load(open(config_path))
    cfg["vox1"] = Path(os.path.expandvars(os.environ.get("VOX1", cfg["vox1"]))).expanduser()
    cfg["num_workers"] = int(os.environ.get("SLURM_CPUS_PER_TASK", cfg.get("num_workers", 4)))
    out_dir = Path(os.environ.get("OUTPUT_DIR", "pair-swap-output"))
    out_dir.mkdir(parents=True, exist_ok=True)
    print("config:", {k: str(v) for k, v in cfg.items()}, flush=True)
    features = cfg.get("domain", "waveform") == "features"
    assert not features or cfg["model"] == "w2vbert", "the feature domain is w2v-BERT 2.0's log-mel input"

    trials = pd.read_csv(cfg["vox1"] / cfg["trials"], sep=" ", names=["label", "enrol", "test"])
    if cfg.get("max_trials"):
        trials = trials.sample(cfg["max_trials"], random_state=0).reset_index(drop=True)
    utts = sorted(set(trials.enrol) | set(trials.test))
    print(f"{len(trials)} trials, {len(utts)} utterances, {trials.enrol.str[:7].nunique()} enrolment speakers", flush=True)

    emb = embed(cfg, utts)
    np.savez(out_dir / "embeddings.npz", utts=np.array(utts), conditions=np.array(conditions(cfg)),
             **{k.split(" ")[0]: v for k, v in emb.items()})

    report({"phase": "analyse", "step": 0, "of": len(emb), "unit": "systems"})
    ix = {u: i for i, u in enumerate(utts)}
    a, t = trials.enrol.map(ix).to_numpy(), trials.test.map(ix).to_numpy()
    labels, speakers = trials.label.to_numpy(), trials.enrol.str[:7].to_numpy()
    conds = conditions(cfg)
    rows, breakdown, sensitivity = [], [], []
    model_name = {"resnet34": "WeSpeaker ResNet34-LM", "w2vbert": "w2v-BERT 2.0 SV",
                  "wavlm": "WavLM Large + ECAPA-TDNN"}[cfg["model"]]
    names = {"model": model_name + (", feature domain" if features else "")}
    if features:
        names["prosody (+ control)"] = "contour (+ control)"
    for done, (key, e) in enumerate(emb.items(), 1):
        name = names.get(key, key)
        if key == "prosody (+ control)":   # z-scored with the OS features of all test utterances (no training)
            e = (e - e[:, 0].mean(0)) / (e[:, 0].std(0) + 1e-9)
        if key == "bag of frames (- control)":
            e = e - e[:, 0].mean(0)
        e = e / np.linalg.norm(e, axis=-1, keepdims=True)
        scores = {c: np.einsum("nd,nd->n", e[a, k], e[t, k]) for k, c in enumerate(conds)}
        np.savez(out_dir / f"scores-{key.split(' ')[0]}.npz", labels=labels, **scores)
        rows += analyse(name, scores, labels, speakers, cfg["n_boot"], cfg["margin_rel"])
        for c in conds:
            breakdown.append({"system": name, "condition": c, "mean_target": scores[c][labels == 1].mean(),
                              "mean_nontarget": scores[c][labels == 0].mean()})
        for b, kind in shuffle_pairs(conds):
            dist = lambda c1, c2: float(np.mean(1 - np.sum(e[:, conds.index(c1)] * e[:, conds.index(c2)], -1)))
            sensitivity.append({"system": name, "b_ms": b, "shuffle": kind, "d_ps_os": dist(f"PS{b}", "OS"),
                                "d_bs_os": dist(f"{kind}{b}", "OS"), "d_bs_bs2": dist(f"{kind}{b}", f"{kind}'{b}")})
        report({"step": done})

    res = pd.DataFrame(rows)
    sens = pd.DataFrame(sensitivity)
    sens["excess"] = sens.d_bs_os - sens.d_ps_os
    res.to_csv(out_dir / "results.csv", index=False)
    pd.DataFrame(breakdown).to_csv(out_dir / "score-breakdown.csv", index=False)
    sens.to_csv(out_dir / "embedding-sensitivity.csv", index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print("\n=== RESULTS (EER in %-points) ===\n", res.round(3).to_string(index=False))
        print("\n=== SCORE BREAKDOWN ===\n", pd.DataFrame(breakdown).round(4).to_string(index=False))
        print("\n=== EMBEDDING SENSITIVITY ===\n", sens.round(4).to_string(index=False), flush=True)
    for r in rows:
        report({"row": "delta", "m": {"system": f'{r["system"]} ({r["shuffle"]})', "b_ms": r["b_ms"], "delta": round(r["delta"], 4),
                                      "delta_lo95": round(r["delta_lo95"], 4), "delta_hi95": round(r["delta_hi95"], 4),
                                      "eer_ps": round(r["eer_ps"], 4), "verdict": r["verdict"]}})
    m = res[res.system == names["model"]]
    at = m[(m.b_ms == 240) & (m.shuffle == "BS")] if ((m.b_ms == 240) & (m.shuffle == "BS")).any() else m.iloc[:1]
    report({"m": {"model_eer_os": round(float(m.eer_os.iloc[0]), 4),
                  "model_mde_240": round(float(at.mde.iloc[0]), 4),
                  "model_margin_240": round(float(at.margin.iloc[0]), 4)}})


if __name__ == "__main__":
    main(sys.argv[1])
