"""Check whether this torch build has the MPS small-matmul bug (wrong results with <16 rows
when the 2nd operand is a transposed view). Run with the venv's python.
Healthy output: every number is ~1e-6. Buggy: 'x @ w.t() (view)' and 'F.linear' show ~0.4-0.7 for M<16."""
import torch, torch.nn.functional as F
torch.manual_seed(0)
K, N = 320, 1280


def rel(a, b):
    return ((a - b).abs().max() / a.abs().max()).item()


def run(name, fn):
    print(f"{name:34s}", " ".join(f"M{M}:{rel(*fn(M)):.2g}" for M in (1, 2, 4, 8, 15, 16)))


def mk(M):
    return torch.randn(M, K), torch.randn(N, K) * 0.05, torch.randn(N)


def view(M):
    x, w, b = mk(M)
    return x @ w.t(), (x.to("mps") @ w.to("mps").t()).cpu()


def contig(M):
    x, w, b = mk(M)
    wt = w.t().contiguous()
    return x @ wt, (x.to("mps") @ wt.to("mps")).cpu()


def linear(M):
    x, w, b = mk(M)
    return F.linear(x, w, b), F.linear(x.to("mps"), w.to("mps"), b.to("mps")).cpu()


print("torch", torch.__version__, "mps available:", torch.backends.mps.is_available())
run("x @ w.t() (view)", view)
run("x @ contiguous(w.t())", contig)
run("F.linear", linear)
