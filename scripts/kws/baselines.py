"""Train and score the keyword-spotting baselines on prepare.py's features.

Models (all read [98 frames x 40 log-mel]):
- bcresnet1: BC-ResNet-1 (Kim et al., Interspeech 2021), following the
  authors' reference implementation (Qualcomm-AI-research/bcresnet): base
  width 8, stages [2, 2, 4, 4], SubSpectralNorm with 5 sub-bands, broadcast
  residual blocks with time dilation 2**stage.
- dscnn: DS-CNN-S (Zhang et al., "Hello Edge", 2017): a 10x4 conv with
  stride 2, four depthwise-separable 3x3 blocks of 64 channels, average
  pooling and a linear classifier.
- gru / lstm: one recurrent layer of --hidden units over the 98 frames and a
  linear readout of the last step, the same shape our model reads.

Training: AdamW (weight decay 1e-2 except BC-ResNet's 1e-3), linear warmup
over the first 5% of updates then cosine decay, batch 100, cross-entropy.
The model with the best validation accuracy over the epochs is the one
scored on test. The learning rate is chosen per model on validation, never
on test (--lr; sweep it with several runs).

--onnx PATH also exports the trained model for scripts/kws/latency.py.

Output: one JSON line on stdout with the model, its parameter count, seed,
learning rate, best validation accuracy, its epoch and its test accuracy.
"""

import argparse
import json
import math
import struct
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def read_seq(path):
    with open(path, "rb") as f:
        if f.read(8) != b"COIMSEQ1":
            raise ValueError(f"{path}: not a COIMSEQ1 file")
        n, steps, width, classes = struct.unpack("<4I", f.read(16))
        ys = np.frombuffer(f.read(4 * n), dtype="<i4").astype(np.int64)
        xs = np.frombuffer(f.read(4 * n * steps * width), dtype="<f4").reshape(n, steps, width)
    return torch.from_numpy(xs.copy()), torch.from_numpy(ys), classes


class SubSpectralNorm(nn.Module):
    def __init__(self, channels, bands=5):
        super().__init__()
        self.bands = bands
        self.bn = nn.BatchNorm2d(channels * bands)

    def forward(self, x):
        n, c, f, t = x.shape
        x = self.bn(x.reshape(n, c * self.bands, f // self.bands, t))
        return x.reshape(n, c, f, t)


class ConvBNAct(nn.Module):
    def __init__(self, cin, cout, stage, kernel=3, stride=1, groups=1, dilate=False, act="relu", ssn=False):
        super().__init__()
        kernel = (kernel, kernel) if isinstance(kernel, int) else kernel
        stride = (stride, stride) if isinstance(stride, int) else stride
        pad, dil = [], []
        for k in kernel:
            rate = 2**stage if dilate and k > 1 else 1
            pad.append(rate * ((k - 1) // 2))
            dil.append(rate)
        self.conv = nn.Conv2d(cin, cout, kernel, stride, tuple(pad), tuple(dil), groups, bias=False)
        self.norm = SubSpectralNorm(cout) if ssn else nn.BatchNorm2d(cout)
        self.act = {"relu": nn.ReLU(), "swish": nn.SiLU(), None: nn.Identity()}[act]

    def forward(self, x):
        return self.act(self.norm(self.conv(x)))


class BCResBlock(nn.Module):
    def __init__(self, cin, cout, stage, stride):
        super().__init__()
        self.transition = cin != cout
        layers = []
        if self.transition:
            layers.append(ConvBNAct(cin, cout, stage, 1, 1))
        layers.append(ConvBNAct(cout, cout, stage, (3, 1), (stride, 1), groups=cout, act=None, ssn=True))
        self.f2 = nn.Sequential(*layers)
        self.f1 = nn.Sequential(
            ConvBNAct(cout, cout, stage, (1, 3), 1, groups=cout, dilate=True, act="swish"),
            nn.Conv2d(cout, cout, 1, bias=False),
            nn.Dropout2d(0.1),
        )

    def forward(self, x):
        shortcut = x
        x = self.f2(x)
        aux = x
        x = self.f1(x.mean(dim=2, keepdim=True)) + aux
        if not self.transition:
            x = x + shortcut
        return F.relu(x)


class BCResNet(nn.Module):
    def __init__(self, base=8, classes=12):
        super().__init__()
        c = [base * 2, base, int(base * 1.5), base * 2, int(base * 2.5), base * 4]
        self.head = nn.Sequential(nn.Conv2d(1, c[0], 5, (2, 1), 2, bias=False), nn.BatchNorm2d(c[0]), nn.ReLU())
        blocks = []
        for stage, n in enumerate([2, 2, 4, 4]):
            chans = [c[stage]] + [c[stage + 1]] * n
            for i in range(n):
                stride = 2 if stage in (1, 2) and i == 0 else 1
                blocks.append(BCResBlock(chans[i], chans[i + 1], stage, stride))
        self.blocks = nn.Sequential(*blocks)
        self.classifier = nn.Sequential(
            nn.Conv2d(c[-2], c[-2], (5, 5), bias=False, groups=c[-2], padding=(0, 2)),
            nn.Conv2d(c[-2], c[-1], 1, bias=False),
            nn.BatchNorm2d(c[-1]),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(c[-1], classes, 1),
        )

    def forward(self, x):  # x: [N, T, F]
        x = x.transpose(1, 2).unsqueeze(1)  # [N, 1, F, T]
        return self.classifier(self.blocks(self.head(x))).flatten(1)


class DSCNN(nn.Module):
    def __init__(self, channels=64, classes=12):
        super().__init__()
        layers = [nn.Conv2d(1, channels, (10, 4), (2, 2), (5, 1), bias=False), nn.BatchNorm2d(channels), nn.ReLU()]
        for _ in range(4):
            layers += [
                nn.Conv2d(channels, channels, 3, 1, 1, groups=channels, bias=False), nn.BatchNorm2d(channels), nn.ReLU(),
                nn.Conv2d(channels, channels, 1, bias=False), nn.BatchNorm2d(channels), nn.ReLU(),
            ]
        self.features = nn.Sequential(*layers)
        self.fc = nn.Linear(channels, classes)

    def forward(self, x):  # [N, T, F] read as a T x F image
        x = self.features(x.unsqueeze(1))
        return self.fc(x.mean(dim=(2, 3)))


class Recurrent(nn.Module):
    def __init__(self, kind, width, hidden, classes=12):
        super().__init__()
        self.rnn = {"gru": nn.GRU, "lstm": nn.LSTM}[kind](width, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, classes)

    def forward(self, x):
        out, _ = self.rnn(x)
        return self.fc(out[:, -1])


def build(name, width, classes, hidden):
    if name == "bcresnet1":
        return BCResNet(8, classes)
    if name == "dscnn":
        return DSCNN(64, classes)
    if name in ("gru", "lstm"):
        return Recurrent(name, width, hidden, classes)
    raise ValueError(name)


def accuracy(model, xs, ys, batch=500):
    model.eval()
    correct = 0
    with torch.no_grad():
        for i in range(0, len(ys), batch):
            correct += (model(xs[i : i + batch]).argmax(1) == ys[i : i + batch]).sum().item()
    return correct / len(ys)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="directory with train.seq, valid.seq, test.seq")
    ap.add_argument("--model", required=True, choices=["bcresnet1", "dscnn", "gru", "lstm"])
    ap.add_argument("--hidden", type=int, default=80)
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--batch", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--device", default="cpu", help="cpu, cuda or mps; latency is measured separately by latency.py")
    ap.add_argument("--onnx", default="")
    ap.add_argument("--save", default="")
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    torch.set_num_threads(a.threads)
    dev = torch.device(a.device)
    tx, ty, classes = read_seq(f"{a.data}/train.seq")
    vx, vy, _ = read_seq(f"{a.data}/valid.seq")
    sx, sy, _ = read_seq(f"{a.data}/test.seq")
    tx, ty, vx, vy, sx, sy = (t.to(dev) for t in (tx, ty, vx, vy, sx, sy))
    model = build(a.model, tx.shape[2], classes, a.hidden).to(dev)
    params = sum(p.numel() for p in model.parameters())
    decay = 1e-3 if a.model == "bcresnet1" else 1e-2
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=decay)
    steps = a.epochs * math.ceil(len(ty) / a.batch)
    warm = max(1, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda u: (u + 1) / warm if u < warm else 0.5 * (1 + math.cos(math.pi * (u - warm) / max(1, steps - warm))))
    gen = torch.Generator().manual_seed(a.seed)
    best, best_epoch, best_state = -1.0, 0, None
    start = time.time()
    for epoch in range(1, a.epochs + 1):
        model.train()
        order = torch.randperm(len(ty), generator=gen).to(dev)
        for i in range(0, len(ty), a.batch):
            idx = order[i : i + a.batch]
            loss = F.cross_entropy(model(tx[idx]), ty[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        val = accuracy(model, vx, vy)
        if val > best:
            best, best_epoch = val, epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    test = accuracy(model, sx, sy)
    if a.save:
        torch.save(best_state, a.save)
    if a.onnx:
        model.eval().cpu()
        torch.onnx.export(model, tx[:1].cpu(), a.onnx, input_names=["x"], output_names=["logits"], dynamo=False)
    print(json.dumps({"model": a.model, "hidden": a.hidden if a.model in ("gru", "lstm") else None, "params": params,
                      "seed": a.seed, "lr": a.lr, "epochs": a.epochs, "val": best, "best_epoch": best_epoch,
                      "test": test, "train_seconds": round(time.time() - start, 1), "device": a.device}))


if __name__ == "__main__":
    main()
