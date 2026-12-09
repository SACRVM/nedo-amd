# NeDO on AMD GPUs (ROCm)

This fork runs [NeDO](https://github.com/zhojyu/nedo) on AMD GPUs through
[AMD's ROCm port of NVIDIA Warp](https://github.com/ROCm/warp). The upstream README stays
unchanged; everything AMD-specific is in this folder and in a few small code changes on the
`amd` branch.

**Tested:** Radeon RX 9070 XT (gfx1201), Linux, ROCm 10.2 wheels, PyTorch 2.15.0+rocm10.2.0,
Triton 3.9.0 (ROCm), Warp `release/1.16.1.amd0` (upstream NeDO pins Warp 1.18.0; it needs only >=1.10).
Other AMD GPUs are untested: AMD lists only Instinct GPUs for its Warp port. Reports welcome.

## Setup

```bash
git clone -b amd https://github.com/SACRVM/nedo-amd.git nedo
cd nedo
GFX=gfx1201 amd/setup-rocm.sh        # your arch: rocminfo | grep -m1 gfx
source ../nedo-rocm-work/venv/bin/activate
```

Then download the examples as in the upstream README and run them unchanged, e.g.

```bash
python infer.py --config examples/configs/jump.yaml --weights checkpoints/2026-12-05.pt --output outputs/jump
```

## What differs from upstream

| Change | Why |
|---|---|
| CUDA graph capture is off on ROCm (`torch.version.hip`), and anywhere with `NEDO_GRAPH=0` | NeDO's graph path uses conditional graph nodes (`wp.capture_if` / `wp.capture_while`); HIP has none, so Warp-ROCm raises an error |
| `triton.language.extra.libdevice` instead of `extra.cuda.libdevice` | backend-neutral; AMD Triton rejects the CUDA-only module (also works on NVIDIA) |
| cloth-cloth contact gradient launch size when `sm_count == 0` | bug on the CPU: the kernel launched with 0 threads, cloth passed through itself ([upstream issue #6](https://github.com/zhojyu/nedo/issues/6)) |
| `NEDO_DEVICE=cpu`, `NEDO_FUSED=0`, `NEDO_DETECT_DEVICE=cuda` | verification only: run Warp and torch on the CPU as a reference; the Triton broad phase has no CPU backend, so it can stay on the GPU |

## Results on the RX 9070 XT (`jump` example: 8,410 vertices, 2,890 steps, 5 iterations)

- **Correctness:** one evaluation on identical inputs, GPU vs CPU: energy gradient max relative error 1.5e-7
  (8.8e-8 at a step with cloth-cloth contact), predictor bit-identical, identical broad-phase pair sets.
  Full rollouts: CPU vs GPU mean 6.1-7.5 mm per vertex, which is the same spread as two GPU runs against
  each other (6.9-7.0 mm; float atomics make GPU runs non-deterministic). No cloth self-intersection in any run.
- **Speed:** 3.55 ms per step (282 steps/s, 0.94x real time at 300 Hz) with the fused Triton network;
  6.7 ms with the plain PyTorch network. Without CUDA graphs, so slower than NeDO's published NVIDIA numbers.

## Pitfalls

- Do **not** set `HSA_OVERRIDE_GFX_VERSION`: with these wheels torch then sees no GPU.
- The base torch wheel alone fails with `hipErrorInvalidKernelFile`; install `amd-torch-device-<gfx>` too.
- With an integrated AMD GPU present, pick the discrete one with `ROCR_VISIBLE_DEVICES` (see `rocminfo`).
- GPU rollouts are not bit-reproducible; compare devices against a GPU-vs-GPU baseline, not against zero.
- NeDO's Morton reorder uses an unstable argsort: the face order can differ between devices
  (vertex order does not). Compute it once before mixing data across devices.

## Licence

NeDO and Warp are Apache-2.0; this fork keeps upstream's `LICENSE`. The changes are marked in the
commits of the `amd` branch. Training NeDO needs SMPL and other datasets with their own licences
(see the upstream README).
