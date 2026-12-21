#!/usr/bin/env python3
"""CPU reproduction of a Cholesky retry bug in a chained-index update.

The retry path in question tries to repair a matrix that failed a Cholesky
factorisation by adding a small ridge to selected diagonal entries. When the
update is written as a chain of two indexings

    h[mask, :, :][:, idx, idx] += ridge

the augmented assignment targets the temporary produced by the second
indexing, not ``h`` itself. ``h`` is left exactly as it was, the factorisation
keeps failing, and the retry loop can spin without making progress.

Writing the update as a single advanced-index expression

    h[:, idx, idx] += ridge

does mutate ``h``, and the same fixture becomes positive definite.

The script needs PyTorch and runs on CPU. It exits 0 when the behaviour above
is reproduced and raises RuntimeError otherwise.
"""

import torch


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def main():
    torch.manual_seed(0)
    dtype = torch.float64

    # A 1x2x2 batch whose single matrix is indefinite: the (1, 1) entry is -0.1.
    h = torch.tensor([[[1.0, 0.0], [0.0, -0.1]]], dtype=dtype)
    idx = torch.arange(2)
    mask = torch.tensor([True])
    ridge = 0.15

    before = h.clone()

    # Chained indexing: the in-place add lands on a temporary.
    h[mask, :, :][:, idx, idx] += ridge
    check(
        torch.equal(h, before),
        "expected the chained-index update to leave h unchanged, but h was modified",
    )

    # The untouched fixture must still fail Cholesky.
    info_before = torch.linalg.cholesky_ex(h).info.item()
    check(
        info_before != 0,
        "expected the original fixture to fail Cholesky, but it factorised",
    )

    # Direct advanced indexing mutates h in place.
    h[:, idx, idx] += ridge
    info_after = torch.linalg.cholesky_ex(h).info.item()
    check(
        info_after == 0,
        "expected the direct diagonal update to make the fixture positive definite",
    )

    expected = torch.tensor([[[1.0 + ridge, 0.0], [0.0, -0.1 + ridge]]], dtype=dtype)
    check(
        torch.allclose(h, expected, rtol=0.0, atol=1e-12),
        "unexpected matrix contents after the direct update",
    )

    print(
        "PASS: chained retry changed a temporary; "
        "direct update repaired the fixture "
        f"(info before={info_before}, after={info_after})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
