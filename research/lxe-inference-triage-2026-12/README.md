# LXE inference portfolio triage

A metadata survey of a public repository portfolio, with a closer read of four
inference and kernel projects and a CPU reproduction of one indexing defect in
the `q4x` Cholesky retry path.

## Scope and method

The survey covers 301 public repositories. Each was routed by repository
metadata into a coarse bucket: `HIGH` for projects that look like core
inference, kernel or systems work, `REVIEW` for adjacent tooling, and `OTHER`
for everything the routing rule did not match. `OTHER` is not a judgement that
a project lacks value; it only means the rule did not fire. Licences are the
values GitHub reports, not a dependency or model-weight licence review.

The four projects discussed below are the ones whose descriptions point at
inference-engine or kernel architecture rather than at applications. The
descriptions are the maintainers' own summaries, so the architectural notes
distinguish what the metadata states from what was actually executed. The only
code-level result here is the `q4x` reproduction.

## The four engines

| Project | Stated role | Stated stack |
|---|---|---|
| [ferrite](https://github.com/lxe/ferrite) | From-scratch, `no_std` x86_64 Linux-ABI-compatible OS kernel | Rust |
| [mgx](https://github.com/lxe/mgx) | Inference engine for Meta Muse-Glimmer-1.5-30B | Rust + CUDA (`sm_86`) |
| [qfnx](https://github.com/lxe/qfnx) | Hybrid engine for Qwen3.8-Flash-Next (177B) | Rust + CUDA + CPU |
| [q4x](https://github.com/lxe/q4x) | Engine for Qwen4-35B-A3B on dual asymmetric RTX 3090s | Rust + CUDA |

`ferrite` sits at a different layer from the other three: it is the operating
system substrate, not a runtime. A Linux-ABI-compatible kernel written without
the standard library is the sort of thing an inference engine could eventually
be hosted on, but the metadata does not claim that the engines run there, so I
do not either. `ferrite-userland`, the companion desktop environment, is
separate again.

The three inference engines share a shape: a Rust host process driving CUDA
kernels on consumer GPUs, specialised per model family rather than offered as a
single general runtime. What distinguishes them is where they put pressure.

- **`mgx`** is the speculative-decoding design. Its description names
  DFlash-2, Zero Entropy Speculation (ZE/MZE) and SuffixDrafterV5 together, so
  it appears to compose several draft strategies against one 30B target on a
  `sm_86` pair. Multiple drafters usually means the interesting question is
  acceptance accounting between them, not raw kernel speed.
- **`qfnx`** is the hybrid design. It puts a 177B model across two asymmetric
  consumer GPUs with the CPU in the loop, which makes host-device placement and
  the PCIe budget the likely constraints rather than arithmetic throughput
  alone.
- **`q4x`** is the memory-format design. EXL3 Trellis quantisation, lossless
  host-RAM PLE and dual-GPU CUDA graphs describe a system built to fit a 35B
  MoE inside two 3090s while keeping graph capture intact across the asymmetry.
  Host-RAM expert storage is the same bet the wider consumer-GPU playbook
  makes: spend bandwidth, not VRAM.

Asymmetry recurs in all three. Two mismatched cards are a scheduling problem
before they are a kernel problem, and each project seems to answer it
differently: extra drafters in `mgx`, CPU offload in `qfnx`, graph-preserving
placement in `q4x`.

## A verified indexing defect in the `q4x` Cholesky retry

A Cholesky retry loop that repairs a failed factorisation by adding a ridge to
selected diagonal entries can be written as a chained index update:

```python
h[mask, :, :][:, idx, idx] += ridge
```

That line does not modify `h`. The second indexing returns a temporary, and the
augmented assignment writes into that temporary. `h` is unchanged, the
factorisation fails again, and the retry makes no progress. The direct form

```python
h[:, idx, idx] += ridge
```

does mutate `h` in place, and the same fixture becomes positive definite.

The reproduction in [`repro_q4x_cholesky.py`](repro_q4x_cholesky.py) pins this
down on CPU with a `1x2x2` batch holding one indefinite matrix,
`[[1.0, 0.0], [0.0, -0.1]]`, a boolean mask over the batch and `arange(2)` over
the diagonal. It checks, in order, that the chained update leaves `h` equal to
a clone taken beforehand, that `torch.linalg.cholesky_ex` still reports a
failure (`info = 2`) on the untouched matrix, that the direct update mutates
`h`, and that the repaired matrix now factorises (`info = 0`) with the expected
`[[1.15, 0.0], [0.0, 0.05]]`.

| Step | Update form | `h` changed | Cholesky `info` |
|---|---|---|---|
| Retry as written | `h[mask, :, :][:, idx, idx] += ridge` | no | 2 |
| Retry corrected | `h[:, idx, idx] += ridge` | yes | 0 |

The practical rule is to avoid chained indexing on the left of an augmented
assignment when the write is meant to persist; index once, or index the tensor
directly.

## Reproduce

The script needs PyTorch and runs entirely on CPU, with no network access and
no model weights.

```bash
CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 python3 repro_q4x_cholesky.py
```

It exits `0` when the behaviour above is reproduced and raises `RuntimeError`
with a specific message otherwise. It has been run under three interpreter
configurations (`-I -B`, `-I -O -B` and `-I -B -W error`) against PyTorch
`2.15.0`, and all three exit `0` with the same output.

## Related repositories

The upstream engines are public:
[ferrite](https://github.com/lxe/ferrite),
[mgx](https://github.com/lxe/mgx),
[qfnx](https://github.com/lxe/qfnx) and
[q4x](https://github.com/lxe/q4x).

Other Moissanite Labs work lives at
[Moissanite-Labs/quant](https://github.com/Moissanite-Labs/quant),
[Moissanite-Labs/kernels](https://github.com/Moissanite-Labs/kernels),
[Moissanite-Labs/stack](https://github.com/Moissanite-Labs/stack) and
[Moissanite-Labs/interp](https://github.com/Moissanite-Labs/interp).
