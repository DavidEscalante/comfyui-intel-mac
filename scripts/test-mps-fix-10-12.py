"""Check mps_fix.py parts 10-12 against the CPU. Usage: python test-mps-fix-10-12.py [path/to/mps_fix.py]

Prints how many cases are wrong before and after loading mps_fix. After should be 0.
"""
import importlib.util
import os
import sys

import torch
import torch.nn.functional as F

TOL = 1e-3


def err(ref, out):
    out = out.cpu().float()
    ref = ref.float()
    if out.shape != ref.shape:
        return float("inf")
    return ((ref - out).abs().max() / (ref.abs().max() + 1e-9)).item()


def cases():
    g = torch.Generator().manual_seed(0)
    r = lambda *s: torch.randn(*s, generator=g)
    sizes = [(1, 768, 2048), (4, 256, 3), (15, 132, 64), (16, 768, 2048), (512, 768, 1), (512, 768, 15),
             (512, 768, 16), (2048, 4096, 8), (3, 3, 3), (64, 64, 4), (2, 129, 2)]
    for M, K, N in sizes:
        a, b, bt = r(M, K), r(K, N), r(N, K).mT
        yield f"@ {M}x{K}x{N}", lambda d, a=a, b=b: a.to(d) @ b.to(d)
        yield f"@ bT {M}x{K}x{N}", lambda d, a=a, bt=bt: a.to(d) @ bt.to(d)
        yield f"matmul {M}x{K}x{N}", lambda d, a=a, b=b: torch.matmul(a.to(d), b.to(d))
        yield f"Tensor.mm bT {M}x{K}x{N}", lambda d, a=a, bt=bt: a.to(d).mm(bt.to(d))
        yield f"mv {M}x{K}", lambda d, a=a, b=b: torch.mv(a.to(d), b[:, 0].contiguous().to(d))
        yield f"vec@mat {K}x{N}", lambda d, a=a, b=b: a[0].to(d) @ b.to(d)
        bias = r(N)
        yield f"addmm {M}x{K}x{N}", lambda d, a=a, b=b, bias=bias: torch.addmm(bias.to(d), a.to(d), b.to(d), beta=0.5, alpha=2)
        w = r(N, K)
        yield f"F.linear {M}x{K}->{N}", lambda d, a=a, w=w, bias=bias: F.linear(a.to(d), w.to(d), bias.to(d))
        yield f"F.linear fp16 {M}x{K}->{N}", lambda d, a=a, w=w: F.linear(a.half().to(d), w.half().to(d)) if d != "cpu" else F.linear(a, w)
        ab, bb = r(3, M, K), r(3, K, N)
        yield f"bmm {M}x{K}x{N}", lambda d, ab=ab, bb=bb: torch.bmm(ab.to(d), bb.to(d))
        yield f"baddbmm bT {M}x{K}x{N}", lambda d, ab=ab, bb=bb: torch.baddbmm(torch.ones(3, M, N).to(d), ab.to(d), bb.mT.contiguous().mT.to(d))
        yield f"einsum ik,nk->in {M}x{K}x{N}", lambda d, a=a, w=w: torch.einsum("ik,nk->in", a.to(d), w.to(d))
        yield f"einsum bid,bjd->bij {M}x{K}x{N}", lambda d, ab=ab, bb=bb: torch.einsum("b i d, b j d -> b i j", ab.to(d), bb.mT.to(d))
        yield f"einsum ...ik,...kn {M}x{K}x{N}", lambda d, ab=ab, bb=bb: torch.einsum("...ik,...kn->...in", ab.to(d), bb.to(d))
        yield f"einsum list ij,jk {M}x{K}x{N}", lambda d, a=a, b=b: torch.einsum("ij,jk->ik", [a.to(d), b.to(d)])
    x, m = r(1000, 2), torch.rand(1000, 1, generator=g) < 0.5
    yield "masked_select (N,1) mask", lambda d: torch.masked_select(x.to(d), m.to(d))
    yield "Tensor.masked_select (N,1) mask", lambda d: x.to(d).masked_select(m.to(d))
    t = r(1, 256, 256, 65).movedim(-1, -3)[:, :64]
    uv = torch.rand(1, 1, 5000, 2, generator=g) * 2 - 1
    yield "grid_sample strided nearest", lambda d: F.grid_sample(t.to(d), uv.to(d), mode="nearest", align_corners=False)
    yield "grid_sample same shape, contiguous", lambda d: F.grid_sample(t.contiguous().to(d), uv.to(d), mode="nearest", align_corners=False)


def run(tag):
    bad = []
    for name, f in cases():
        try:
            e = err(f("cpu"), f("mps"))
        except Exception as ex:  # noqa: BLE001
            e, name = float("inf"), f"{name} ({type(ex).__name__}: {ex})"
        if e > TOL:
            bad.append((name, e))
    print(f"{tag}: {len(bad)} wrong")
    for name, e in bad:
        print(f"   {e:8.3f}  {name}")
    return bad


if __name__ == "__main__":
    if os.environ.get("SKIP_BEFORE") != "1":
        run("before mps_fix")
    path = sys.argv[1] if len(sys.argv) > 1 else os.path.expanduser("~/ComfyUI/mps_fix.py")
    spec = importlib.util.spec_from_file_location("mps_fix", path)
    spec.loader.exec_module(importlib.util.module_from_spec(spec))
    sys.exit(1 if run("after mps_fix") else 0)
