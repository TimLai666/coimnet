"""Build the standard Speech Commands v2 12-class keyword-spotting features.

Every model in the comparison (ours in Go, the PyTorch baselines) trains and
is scored on the files this script writes, so they see the same inputs.

Protocol (the one TensorFlow's speech_commands/input_data.py and the papers
that report v2-12 use):
- Classes: 0 _silence_, 1 _unknown_, then yes no up down left right on off
  stop go.
- Train and validation come from the full v2 release, split by its
  validation_list.txt and testing_list.txt. In each split, _unknown_ is a
  seeded sample of the other 25 words and _silence_ is 1 s crops of
  _background_noise_ scaled by U(0, 1), each 10% as many clips as the ten
  keywords together.
- Test is the separately released v0.02 test set (4,890 clips with real
  _silence_ and _unknown_ folders), so it does not depend on our sampling.
- Features: 16 kHz audio padded or cut to 1 s, 40 log-mel energies over
  30 ms Hann windows every 10 ms (98 frames, 512-point FFT, 20-8000 Hz,
  HTK mel scale), log(mel + 1e-6), then each of the 40 bands standardized
  with the training split's mean and standard deviation.
- --augment K appends K extra copies of the training split, each clip time
  shifted by up to +-100 ms and, with probability 0.8, mixed with a random
  background noise crop at volume U(0, 0.1). Validation and test are never
  augmented.

Output, one file per split (train.seq, valid.seq, test.seq), little endian:
  8 bytes  b"COIMSEQ1"
  uint32   count, steps (98), width (40), classes (12)
  int32    labels[count]
  float32  features[count][steps][width]
plus stats.json with the class names, the normalization and the counts.

Usage: python3 prepare.py --full DIR --test DIR --out DIR [--augment K]
DIR for --full is the extracted speech_commands_v0.02.tar.gz, --test the
extracted speech_commands_test_set_v0.02.tar.gz. Needs only numpy.
"""

import argparse
import json
import os
import struct
import sys
import wave

import numpy as np

KEYWORDS = ["yes", "no", "up", "down", "left", "right", "on", "off", "stop", "go"]
CLASSES = ["_silence_", "_unknown_"] + KEYWORDS
RATE = 16000
WINDOW, HOP, NFFT, MELS = 480, 160, 512, 40
STEPS = 1 + (RATE - WINDOW) // HOP  # 98


def read_wav(path):
    with wave.open(path, "rb") as w:
        if w.getframerate() != RATE or w.getsampwidth() != 2 or w.getnchannels() != 1:
            raise ValueError(f"{path}: want 16 kHz 16-bit mono")
        x = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768
    return x


def fit(x):
    out = np.zeros(RATE, dtype=np.float32)
    out[: min(len(x), RATE)] = x[:RATE]
    return out


def mel_filters():
    hz_to_mel = lambda f: 2595 * np.log10(1 + f / 700)
    mel_to_hz = lambda m: 700 * (10 ** (m / 2595) - 1)
    edges = mel_to_hz(np.linspace(hz_to_mel(20), hz_to_mel(8000), MELS + 2))
    freqs = np.arange(NFFT // 2 + 1) * RATE / NFFT
    fb = np.zeros((MELS, NFFT // 2 + 1))
    for m in range(MELS):
        lo, mid, hi = edges[m], edges[m + 1], edges[m + 2]
        fb[m] = np.clip(np.minimum((freqs - lo) / (mid - lo), (hi - freqs) / (hi - mid)), 0, None)
    return fb


FILTERS = mel_filters()
HANN = np.hanning(WINDOW + 1)[:-1]


def log_mel(x):
    idx = np.arange(WINDOW)[None, :] + HOP * np.arange(STEPS)[:, None]
    frames = x[idx] * HANN
    power = np.abs(np.fft.rfft(frames, n=NFFT)) ** 2
    return np.log(power @ FILTERS.T + 1e-6).astype(np.float32)  # [STEPS, MELS]


def noise_clips(full):
    d = os.path.join(full, "_background_noise_")
    return [read_wav(os.path.join(d, f)) for f in sorted(os.listdir(d)) if f.endswith(".wav")]


def crop(noises, rng):
    n = noises[rng.integers(len(noises))]
    start = rng.integers(len(n) - RATE + 1)
    return n[start : start + RATE]


def split_lists(full):
    read = lambda name: set(open(os.path.join(full, name)).read().split())
    val, test = read("validation_list.txt"), read("testing_list.txt")
    splits = {"train": [], "valid": []}
    for word in sorted(os.listdir(full)):
        d = os.path.join(full, word)
        if not os.path.isdir(d) or word.startswith("_"):
            continue
        for f in sorted(os.listdir(d)):
            rel = f"{word}/{f}"
            if rel in test:
                continue
            splits["valid" if rel in val else "train"].append(rel)
    return splits


def sample_split(files, rng):
    """Keywords, 10% unknown, 10% silence: (path or None, label)."""
    known = [(f, CLASSES.index(f.split("/")[0])) for f in files if f.split("/")[0] in KEYWORDS]
    others = [f for f in files if f.split("/")[0] not in KEYWORDS]
    extra = (len(known) * 10 + 99) // 100
    unknown = [(others[i], 1) for i in rng.choice(len(others), extra, replace=False)]
    return known + unknown + [(None, 0)] * extra


def build(items, full, noises, rng, augment=False):
    xs = np.empty((len(items), STEPS, MELS), dtype=np.float32)
    ys = np.empty(len(items), dtype=np.int32)
    for i, (rel, label) in enumerate(items):
        if rel is None:
            audio = crop(noises, rng) * rng.uniform(0, 1)
        else:
            audio = fit(read_wav(os.path.join(full, rel)))
        if augment:
            shift = int(rng.integers(-1600, 1601))
            audio = np.roll(audio, shift)
            if shift > 0:
                audio[:shift] = 0
            elif shift < 0:
                audio[shift:] = 0
            if rng.uniform() < 0.8:
                audio = audio + crop(noises, rng) * rng.uniform(0, 0.1)
        xs[i] = log_mel(audio.astype(np.float32))
        ys[i] = label
    return xs, ys


def write(path, xs, ys):
    with open(path, "wb") as f:
        f.write(b"COIMSEQ1")
        f.write(struct.pack("<4I", len(ys), STEPS, MELS, len(CLASSES)))
        f.write(ys.astype("<i4").tobytes())
        f.write(xs.astype("<f4").tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", required=True)
    ap.add_argument("--test", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--augment", type=int, default=0)
    ap.add_argument("--seed", type=int, default=59185)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    noises = noise_clips(a.full)
    lists = split_lists(a.full)
    items = {s: sample_split(lists[s], rng) for s in ("train", "valid")}
    items["test"] = [(f"{c}/{f}", CLASSES.index(c)) for c in CLASSES for f in sorted(os.listdir(os.path.join(a.test, c)))]
    data = {}
    for s in ("train", "valid", "test"):
        full = a.test if s == "test" else a.full
        data[s] = build(items[s], full, noises, rng)
        print(f"{s}: {len(data[s][1])} clips", file=sys.stderr)
    for k in range(a.augment):
        xs, ys = build(items["train"], a.full, noises, rng, augment=True)
        data["train"] = (np.concatenate([data["train"][0], xs]), np.concatenate([data["train"][1], ys]))
        print(f"train augment copy {k + 1}", file=sys.stderr)
    mean = data["train"][0].mean(axis=(0, 1))
    std = data["train"][0].std(axis=(0, 1)) + 1e-6
    for s, (xs, ys) in data.items():
        write(os.path.join(a.out, f"{s}.seq"), (xs - mean) / std, ys)
    counts = {s: np.bincount(ys, minlength=len(CLASSES)).tolist() for s, (_, ys) in data.items()}
    json.dump({"classes": CLASSES, "steps": STEPS, "width": MELS, "mean": mean.tolist(), "std": std.tolist(),
               "counts": counts, "augment": a.augment, "seed": a.seed}, open(os.path.join(a.out, "stats.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
