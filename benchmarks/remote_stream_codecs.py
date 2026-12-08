"""Replay stream-codec audit captures through public RemoteEnv over TCP.

One process (including both peers). Use CUDA_VISIBLE_DEVICES=0 for NVENC.
Capture instructions: unienv-sim-audits/stream-codec-bench/README.md.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from unienv_interface.backends.numpy import NumpyComputeBackend as B
from unienv_interface.env_base.env import Env
from unienv_interface.remote import RemoteClient, RemoteServer
from unienv_interface.space import BoxSpace


CASES = {
    "rgb": ("raw", "zstd", "jpeg", "rgb-delta", "h264-cpu", "h264", "h264-cuda"),
    "depth": ("raw", "zstd", "depth-xor", "depth-mm", "depth-mm-delta"),
    "seg_link": ("raw", "zstd"),
}


class Replay(Env):
    backend, device = B, None

    def __init__(self, array, kind, index, cuda=False):
        self.batch_size = array.shape[1]
        self.action_space = BoxSpace(B, 0, 1, np.int32, shape=(1,))
        metadata = {"kind": {"rgb": "image", "depth": "depth", "seg_link": "segmentation"}[kind]}
        limits = (0, 255) if kind == "rgb" else (-1, 2**30) if kind == "seg_link" else (0., np.inf)
        self.observation_space = BoxSpace(B, *limits, array.dtype, shape=array.shape[1:], metadata=metadata)
        self.index, self.array = index, array
        if cuda:
            import torch
            # The capture is host-backed; move it once, outside the timing.
            self.array = torch.from_numpy(np.array(array)).to("cuda:0")

    def reset(self, *, mask=None, seed=None, **kwargs):
        self.index = seed or 0
        return None, self.array[self.index], {}

    def step(self, action):
        self.index += 1
        return self.array[self.index], 0, False, False, {}

    def render(self):
        return None


def trial(array, kind, mode, reset):
    index = 0
    host = Replay(array, kind, index, cuda=mode == "h264-cuda")
    options = {"lossless": mode == "zstd"}
    if mode == "jpeg":
        options["compress"] = {"image": "jpeg:90"}
    elif mode not in {"raw", "zstd"}:
        if mode.startswith("h264"):
            options["stream_codecs"] = {"image": {"codec": "h264", "encoder": "cpu" if mode.endswith("cpu") else "auto", "qp": 20}}
        else:
            options["stream_codecs"] = {"image" if kind == "rgb" else "depth": mode}
    stats, implementation = [], None
    with RemoteServer() as server:
        server.register("camera", host)
        address = server.listen("tcp://127.0.0.1:0")
        with RemoteClient.connect(address, timeout=10, **options) as client:
            if options.get("stream_codecs") and not client._stream_spec:
                return {"skipped": "codec unavailable"}
            env = client.env("camera")
            recv = client.transport.recv
            sizes = []

            def measure_frames():
                doc, blobs = recv()
                sizes.append(8 + 8 * len(blobs) + len(doc) + sum(map(len, blobs)))
                return doc, blobs

            client.transport.recv = measure_frames
            host_stream = server._connections[0].stream
            # The receiver may already be in recv() when the counter is installed.
            env.reset()
            for index in range(1, len(array)):
                start = perf_counter_ns()
                if index == reset:
                    env.reset(seed=reset)
                else:
                    env.step(None)
                elapsed_ms = (perf_counter_ns() - start) / 1e6
                stats.append((index, elapsed_ms, sizes[-1]))
            if mode.startswith("h264"):
                resources, _ = host_stream._resources["camera"]
                implementation = next(iter(resources.values()))[1][0][:2] if resources else None
    data = np.asarray(stats)
    normal = data[(data[:, 0] >= 10) & (data[:, 0] != reset)]
    medians = {str(rate): float(np.median(normal[:, 1] + normal[:, 2] * .008 / rate)) for rate in (1000, 100, 20)}
    return {"mean_kib": float(normal[:, 2].mean() / 1024), "rpc_p50_ms": float(np.median(normal[:, 1])),
            "rpc_p99_ms": float(np.quantile(normal[:, 1], .99)), "modeled_p50_ms": medians,
            "reset_kib": float(data[reset-1, 2] / 1024), "video_implementation": implementation}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--datasets", default="single,batch16")
    parser.add_argument("--cameras", default="static,wrist")
    parser.add_argument("--kinds", default="rgb,depth,seg_link")
    parser.add_argument("--modes")
    args = parser.parse_args()
    for dataset in args.datasets.split(","):
        root = args.capture / dataset
        reset = json.loads((root / "capture.json").read_text())["reset"]
        for camera in args.cameras.split(","):
            for kind in args.kinds.split(","):
                array = np.load(root / f"{camera}-{kind}.npy", mmap_mode="r")
                for mode in CASES[kind]:
                    if args.modes and mode not in args.modes.split(","):
                        continue
                    result = trial(array, kind, mode, reset)
                    print(json.dumps(dict(dataset=dataset, camera=camera, kind=kind, mode=mode, **result)), flush=True)


if __name__ == "__main__":
    main()
