---
title: Edge and on-device inference (ONNX, TensorRT, Core ML, mobile)
category: deployment
tags: [edge, on-device, onnx, onnxruntime, tensorrt, coreml, tflite, mobile, jetson]
use_cases:
  - "run an image model on a phone or camera without sending data to the cloud"
  - "export a PyTorch model to ONNX and speed it up with ONNX Runtime"
  - "deploy a detector on an NVIDIA Jetson or similar edge box"
  - "run a small LLM on a laptop or phone offline"
status: stable
last_verified: 2026-12-31
sources:
  - https://onnxruntime.ai/docs/
  - https://pytorch.org/docs/stable/onnx.html
  - https://docs.nvidia.com/deeplearning/tensorrt/
  - https://apple.github.io/coremltools/
  - https://docs.pytorch.org/docs/stable/onnx.html
  - https://onnxruntime.ai/docs/execution-providers/index.html
  - https://onnxruntime.ai/docs/how-to/quantization.html
  - https://mlcommons.org/2026/07/mlperf-inference-v61-edge-agentic/
---

# Edge and on-device inference (ONNX, TensorRT, Core ML, mobile)

## Summary
Edge deployment runs models on the device that produces the data (phone, camera, robot, laptop, factory gateway). It can reduce network latency and bandwidth, work offline and keep raw data local; device compute or thermal throttling may dominate latency. The cost is tight memory, power and compute, so models are exported to portable formats and optimized (quantized, fused) per runtime.

## Key concepts
- ONNX: open interchange format; ONNX Runtime executes it on CPU and via execution providers (CUDA, TensorRT, DirectML, Core ML, others).
- TensorRT: NVIDIA's compiler/runtime producing optimized engines for a specific GPU; best on NVIDIA GPUs and Jetson.
- Core ML: Apple's format and runtime (Neural Engine, GPU, CPU); convert with `coremltools`.
- TensorFlow Lite / LiteRT and ExecuTorch: Google's and PyTorch's mobile runtimes (check current docs for naming and status).
- llama.cpp / MLX for LLMs on laptops and Apple Silicon ([[llama-cpp-gguf]]).
- Optimizations: INT8/FP16 quantization, pruning, distillation, smaller architectures ([[quantization]], [[small-language-models]]).

## When to use / scenarios
- Retail/factory cameras running detection locally ([[object-detection]], [[video-analytics]]).
- Privacy-critical apps (health, personal photos) where raw data must not leave the device.
- Poor-connectivity field tools, voice commands on a handheld.
- Not worth it when the model is huge and traffic is low: call a server instead.

## Setup & code
Export PyTorch to ONNX and run it:
```bash
uv add torch onnx onnxruntime onnxscript
```
```python
import tempfile
from pathlib import Path
import torch, numpy as np, onnxruntime as ort

torch.manual_seed(0)
model = torch.nn.Sequential(torch.nn.Linear(4, 2)).eval()
x = torch.randn(1, 4)
with tempfile.TemporaryDirectory() as tmp:
    path = str(Path(tmp) / "m.onnx")
    # Explicit legacy exporter for this simple backwards-compatible smoke test.
    torch.onnx.export(model, x, path, input_names=["x"], output_names=["y"],
                      dynamo=False, dynamic_axes={"x": {0: "batch"}, "y": {0: "batch"}})
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    for size in (1, 3):
        sample = torch.randn(size, 4)
        with torch.no_grad():
            expected = model(sample).numpy()
        actual = sess.run(["y"], {"x": sample.numpy()})[0]
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
    print("ONNX/PyTorch parity checked for two batch sizes")
```
For new export workflows, the current PyTorch docs recommend the dynamo exporter (`dynamo=True`, use `dynamic_shapes` for variable inputs, and the ONNX Script dependency). The smoke test above explicitly opts into the legacy path for compatibility. Verify the export against the target runtime, not just the converter's exit status.

GPU: install the GPU build of ONNX Runtime and list providers, e.g. `["CUDAExecutionProvider", "CPUExecutionProvider"]`; package names and CUDA pairings are in the ONNX Runtime install docs, so check them for your versions. Verify `ort.get_available_providers()`, inspect session providers and profile actual graph placement: a requested accelerator or provider priority does not guarantee every operator runs there.

TensorRT (NVIDIA GPU/Jetson): build an engine from the ONNX file with the `trtexec` tool shipped with TensorRT, then run via the TensorRT runtime or ONNX Runtime's TensorRT provider; see NVIDIA docs for exact flags.

Core ML: `coremltools` converts PyTorch models (`ct.convert(traced_model, inputs=[...])`) into `.mlpackage` files for Xcode; see its docs for current API.

Validate after every conversion: compare outputs to the original on a test set (tolerance, e.g. 1e-3 for FP32; measure task metrics for INT8).

### Deployment benchmark and release gate (2026)

MLCommons' July 2026 MLPerf Inference v6.1 edge-agentic benchmark call combines a tool-calling accuracy gate (BFCL v4) with replayed multi-turn coding trajectories under a single-device latency workload. It illustrates why throughput alone is insufficient for an edge agent. A replay benchmark does not prove an autonomous agent will solve unseen tasks.

ONNX Runtime's quantization guide generally suggests static calibration for CNNs and dynamic quantization for transformer/RNN workloads; treat that as a starting point. Layer/operator support and accelerator kernels can reverse expected speedups. Compare FP32/FP16/INT8 on the actual device with representative calibration data disjoint from the test set. Measure graph fallback, end-to-end frame or request latency, accuracy, memory, power and degradation after sustained warm operation.

For a camera product such as an industrial monitoring pipeline, benchmark capture, decode, resize, inference, post-processing, tracking and alerts. Report per-camera throughput, dropped/stale frames, p95 end-to-end event latency, per-class recall/precision, false alerts per hour and energy per processed frame. Test network loss, reconnect, thermal soak, multiple concurrent streams, and failed updates. Use signed versioned model packages and staged deployment with previous-version rollback. Do not infer camera capacity from model-only FPS.

For local LLMs, a first-order dense model weight estimate is parameters × bits per weight / 8 bytes, excluding quantization metadata, KV-cache, runtime buffers and visual encoders. Measure peak RAM/VRAM at the required context length and concurrency before claiming a model fits.

Standalone release gate: synthetic device measurements, not a hardware benchmark. Tune thresholds on your product requirements; fail closed on missing measurements.

```python
from math import ceil

def p95(samples):
    if not samples or any(x < 0 for x in samples):
        raise ValueError("non-negative latency samples required")
    return sorted(samples)[ceil(len(samples) * 0.95) - 1]

def release(m, min_recall=.90, max_latency_ms=150, memory_mb=4096):
    required = {"recall", "latency_ms", "peak_mb", "drop_rate", "offline_ok"}
    if required - m.keys():
        return False
    return (0 <= m["drop_rate"] <= .01 and min_recall <= m["recall"] <= 1
            and 0 <= m["peak_mb"] <= memory_mb and m["offline_ok"] is True
            and p95(m["latency_ms"]) <= max_latency_ms)

good = dict(recall=.94, latency_ms=[55] * 19 + [100], peak_mb=1900,
            drop_rate=.005, offline_ok=True)
assert release(good)
assert not release(dict(good, recall=.85))
assert not release(dict(good, latency_ms=[55] * 18 + [200, 250]))
assert not release(dict(good, peak_mb=5000))
assert not release(dict(good, offline_ok=False))
assert not release({"recall": .99})
```

Use real warm-run device logs to populate the gate. Report latency percentiles with sample counts, model/runtime versions and power mode. A passed synthetic gate proves only the decision logic.

## Choosing / trade-offs
- Portability (ONNX Runtime) vs peak speed (TensorRT, Core ML native): vendor runtimes are faster but lock you in per platform.
- Quantization: INT8 gives big speed/size gains with accuracy risk; calibrate on representative data.
- On-device vs server: device wins on latency/privacy/offline; server wins on model size, easy updates and centralized monitoring.
- Edge LLMs: pick the smallest model that passes your eval; expect limited context and speed.

## Gotchas
- Not all PyTorch ops export; dynamic control flow and custom ops need rewriting.
- TensorRT engines are tied to GPU architecture and TensorRT version; rebuild per target.
- Preprocessing (resize, normalization) must be identical on-device; most accuracy bugs live there.
- Thermal throttling and battery limits make benchmarks on a cold device optimistic.
- Shipping weights in an app exposes them; weigh model-theft risk and license terms ([[model-licenses]]).
- Updating models on thousands of devices needs a rollout and rollback mechanism ([[mlops-lifecycle]]).

## Related
- [[quantization]] - shrinking models.
- [[small-language-models]] - models for constrained hardware.
- [[wake-word-detection]] - always-on keyword spotting on microcontrollers and Pi-class devices.
- [[mlx-on-apple-silicon]] - running and fine-tuning models on Macs.
- [[llama-cpp-gguf]] - LLMs on CPUs and phones.
- [[object-detection]], [[image-classification]] - typical edge workloads.
- [[gpu-cuda-setup]] - NVIDIA basics.
- [[onnx-and-triton-inference-server]] - serving the same ONNX models server-side with dynamic batching.
- [[intel-gpu-and-openvino-setup]] - OpenVINO on Intel laptop GPUs and NPUs.
- [[in-browser-llm-inference]] - WebGPU and WASM inference in a web page (WebLLM, Transformers.js).
- See also (SE KB): https://github.com/faheemkhaskheli9/Software-Engineering-KnowledgeBase/blob/main/reliability/deployment-strategies.md - staged rollouts of new models to devices.

## References
- PyTorch ONNX exporter API: https://docs.pytorch.org/docs/stable/onnx.html
- ONNX Runtime execution providers: https://onnxruntime.ai/docs/execution-providers/index.html
- ONNX Runtime quantization: https://onnxruntime.ai/docs/how-to/quantization.html
- MLCommons, Edge Agentic Inference v6.1 benchmark call (July 2026): https://mlcommons.org/2026/07/mlperf-inference-v61-edge-agentic/
- ONNX Runtime: https://onnxruntime.ai/docs/
- PyTorch ONNX export: https://pytorch.org/docs/stable/onnx.html
- TensorRT: https://docs.nvidia.com/deeplearning/tensorrt/
- coremltools: https://apple.github.io/coremltools/
