"""Export the small network to ONNX, shrink it to int8, score every frame with both.

Calibration uses training sites only. Both files run on the CPU in ONNX Runtime.
"""
import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd

from . import config as C
from .frames import H, W, load, manifest, normalise

MODELS = C.ROOT / "models"
FP32, INT8 = MODELS / "hedgehog_fp32.onnx", MODELS / "hedgehog_int8.onnx"


def export(seed):
    import torch

    from .net import GridNet
    model = GridNet(pretrained=False)
    model.load_state_dict(torch.load(C.DATA / "models" / f"final_seed{seed}.pt", weights_only=True))
    MODELS.mkdir(exist_ok=True)
    torch.onnx.export(model.eval(), torch.zeros(1, 3, H, W), str(FP32), input_names=["x"],
                      output_names=["score"], dynamic_axes={"x": {0: "n"}, "score": {0: "n"}},
                      opset_version=17, dynamo=False)


def shrink(calib):
    import onnx
    from onnxruntime.quantization import (CalibrationDataReader, CalibrationMethod, QuantFormat,
                                          QuantType, quantize_static)
    from onnxruntime.quantization.shape_inference import quant_pre_process

    class Reader(CalibrationDataReader):
        def __init__(self):
            self.it = iter([{"x": normalise(calib[i:i + 1])} for i in range(len(calib))])

        def get_next(self):
            return next(self.it, None)

    with tempfile.TemporaryDirectory() as d:
        pre = Path(d) / "pre.onnx"
        quant_pre_process(str(FP32), str(pre), skip_symbolic_shape=True)
        # The first two layers hold 0.04 % of the weights but caused most of the int8 error.
        first_two = [n.name for n in onnx.load(pre).graph.node if n.op_type == "Conv"][:2]
        quantize_static(str(pre), str(INT8), Reader(), quant_format=QuantFormat.QDQ,
                        per_channel=True, activation_type=QuantType.QUInt8,
                        weight_type=QuantType.QInt8, calibrate_method=CalibrationMethod.MinMax,
                        # 7-bit weights: with 8 bits, x86 CPUs that have AVX2 but no VNNI
                        # overflow without an error and the scores change completely.
                        reduce_range=True, nodes_to_exclude=first_two)


def session(path, threads=0):
    o = ort.SessionOptions()
    o.intra_op_num_threads = threads
    return ort.InferenceSession(str(path), o, providers=["CPUExecutionProvider"])


def score(path, x, batch=32):
    s = session(path)
    return np.concatenate([s.run(None, {"x": normalise(x[i:i + batch])})[0][:, 0]
                           for i in range(0, len(x), batch)])


def latency_ms(path, x, n=60):
    s, one = session(path, threads=1), normalise(x[:1])
    t = []
    for _ in range(n):
        t0 = time.perf_counter()
        s.run(None, {"x": one})
        t.append(time.perf_counter() - t0)
    return float(np.median(t[10:]) * 1000)


def run(seed=0, calib=200):
    m = manifest()
    export(seed)
    tr = m[m.split == "train"].sample(calib, random_state=C.SEED)
    shrink(load(tr.id))
    x, info = load(m.id), {}
    for name, path in (("fp32", FP32), ("int8", INT8)):
        pd.DataFrame(dict(id=m.id, score=score(path, x))).to_parquet(C.DATA / f"scores_{name}.parquet")
        info[name] = dict(bytes=path.stat().st_size, laptop_ms_one_thread=latency_ms(path, x))
        print(name, info[name])
    info["seed"] = seed
    C.RESULTS.mkdir(exist_ok=True)
    (C.RESULTS / "model_size.json").write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--seed", type=int, default=0)
    run(a.parse_args().seed)
