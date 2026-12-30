"""Exercise Windows oneDNN int8 kernels in a disposable process before pytest."""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def exercise() -> None:
    import torch
    from torch import nn

    engines = torch.backends.quantized.supported_engines
    print(torch.__version__, torch.backends.cpu.get_cpu_capability(), engines,
          torch.backends.quantized.engine, flush=True)
    if torch.backends.quantized.engine != "onednn" or "qnnpack" in engines:
        return
    print("Checking oneDNN int8", flush=True)
    torch.manual_seed(0)
    with torch.no_grad():
        for width, out in [(64, 32), (32, 10), (16, 3)]:
            layer = nn.Linear(width, out).eval()
            batch = torch.rand(128, width)
            expected = layer(batch)
            print(f"dynamic int8 {width} -> {out}", flush=True)
            dynamic = torch.ao.quantization.quantize_dynamic(
                nn.Sequential(layer), {nn.Linear}, dtype=torch.qint8)
            torch.testing.assert_close(dynamic(batch), expected, atol=0.08, rtol=0.05)
            print(f"static int8 {width} -> {out}", flush=True)
            static = nn.quantized.Linear(width, out)
            static.set_weight_bias(torch.quantize_per_tensor(layer.weight, 0.002, 0, torch.qint8),
                                   layer.bias)
            static.scale, static.zero_point = 0.02, 128
            inputs = torch.quantize_per_tensor(batch, 1 / 255, 0, torch.quint8)
            torch.testing.assert_close(static(inputs).dequantize(), expected, atol=0.08, rtol=0.05)


def check() -> None:
    cmd = [sys.executable, __file__, "--child"]
    env = dict(os.environ, ONEDNN_VERBOSE="1")
    result = subprocess.run(cmd, env=env, timeout=120, stdout=subprocess.PIPE)
    print(result.stdout.decode(errors="replace"), flush=True)
    code = result.returncode
    if not code:
        return
    if (code not in (0xC000001D, 0xC000001D - 2**32)
            or b"Checking oneDNN int8" not in result.stdout
            or any(key in env for key in ("ONEDNN_MAX_CPU_ISA", "DNNL_MAX_CPU_ISA"))):
        raise SystemExit(f"int8 check failed with code {code}")
    print("Windows illegal instruction. Repeating the same check with AVX2.", flush=True)
    subprocess.run(cmd, env=dict(env, ONEDNN_MAX_CPU_ISA="AVX2"), check=True, timeout=120)
    print("::warning::Default int8 dispatch crashed. Running the full suite with AVX2.")
    with Path(os.environ["GITHUB_ENV"]).open("a", encoding="utf-8") as stream:
        stream.write("ONEDNN_MAX_CPU_ISA=AVX2\n")


if __name__ == "__main__":
    if sys.argv[1:] == ["--child"]:
        exercise()
    else:
        check()
