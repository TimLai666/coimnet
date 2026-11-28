"""Single-thread, batch-1 latency of an exported keyword-spotting baseline.

Runs one ONNX model (from baselines.py --onnx) under ONNX Runtime with one
intra-op and one inter-op thread, one clip at a time, the way a keyword
spotter runs on a device. Each measured call scores one test clip; clips
cycle through the test set so the timing covers real inputs.

Reports the median and the 10th/90th percentile of per-clip latency over
--runs calls after --warmup calls, the test accuracy of the ONNX model on
the clips it scored, and the process's peak resident memory (ru_maxrss).
Run each model in its own process so peak memory is that model's alone.

Output: one JSON line on stdout.
"""

import argparse
import json
import resource
import struct
import sys
import time

import numpy as np
import onnxruntime as ort


def read_seq(path):
    with open(path, "rb") as f:
        if f.read(8) != b"COIMSEQ1":
            raise SystemExit(f"{path}: not a COIMSEQ1 file")
        n, steps, width, classes = struct.unpack("<4I", f.read(16))
        ys = np.frombuffer(f.read(4 * n), dtype="<i4")
        xs = np.frombuffer(f.read(4 * n * steps * width), dtype="<f4").reshape(n, steps, width)
    return xs, ys, classes


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="ONNX file from baselines.py --onnx")
    p.add_argument("--test", required=True, help="test.seq from prepare.py")
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--runs", type=int, default=2000)
    a = p.parse_args()

    xs, ys, _ = read_seq(a.test)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(a.model, opts, providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name

    clips = [np.ascontiguousarray(xs[i : i + 1]) for i in range(len(xs))]
    for i in range(a.warmup):
        sess.run(None, {name: clips[i % len(clips)]})

    times = np.empty(a.runs)
    correct = 0
    for i in range(a.runs):
        j = i % len(clips)
        t0 = time.perf_counter()
        out = sess.run(None, {name: clips[j]})[0]
        times[i] = time.perf_counter() - t0
        correct += int(out[0].argmax() == ys[j])

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    peak_mb = peak / (1024 * 1024) if sys.platform == "darwin" else peak / 1024
    print(json.dumps({
        "model": a.model,
        "runtime": f"onnxruntime {ort.__version__}",
        "threads": 1,
        "batch": 1,
        "runs": a.runs,
        "median_ms": round(float(np.median(times)) * 1e3, 4),
        "p10_ms": round(float(np.percentile(times, 10)) * 1e3, 4),
        "p90_ms": round(float(np.percentile(times, 90)) * 1e3, 4),
        "accuracy_on_scored_clips": round(correct / a.runs, 4),
        "peak_rss_mb": round(peak_mb, 1),
    }))


if __name__ == "__main__":
    main()
