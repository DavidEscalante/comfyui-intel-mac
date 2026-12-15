"""Compare many ops used by Stable Diffusion UNets on MPS vs CPU (fp32 and fp16). Prints only BAD ones plus a summary.
Run with the venv's python. Exit code is not used; read the output."""
import math, torch, torch.nn.functional as F
torch.manual_seed(0)
bad, total = [], 0


def chk(name, fn, *args, tol=2e-3, dtypes=(torch.float32, torch.float16)):
    global total
    for dt in dtypes:
        total += 1
        try:
            cpu = fn(*[a.float() if torch.is_tensor(a) and a.is_floating_point() else a for a in args])
            mps = fn(*[a.to("mps", dt) if torch.is_tensor(a) and a.is_floating_point() else (a.to("mps") if torch.is_tensor(a) else a) for a in args]).float().cpu()
            rel = ((cpu.float() - mps).abs().max() / (cpu.abs().max() + 1e-9)).item()
            if not math.isfinite(rel) or rel > (tol if dt == torch.float32 else 3e-2):
                bad.append((name, str(dt)[6:], round(rel, 4)))
        except Exception as e:
            bad.append((name, str(dt)[6:], "ERR " + str(e)[:60]))


x = torch.randn(2, 320, 64, 64); w = torch.randn(320, 320, 3, 3) * 0.05; b = torch.randn(320)
t3 = torch.randn(2, 4096, 320); t2 = torch.randn(2, 320)
chk("conv2d 3x3", lambda a, w, b: F.conv2d(a, w.to(a.dtype), b.to(a.dtype), padding=1), x, w, b)
chk("conv2d stride2", lambda a, w, b: F.conv2d(a, w.to(a.dtype), b.to(a.dtype), stride=2, padding=1), x, w, b)
chk("group_norm", lambda a: F.group_norm(a, 32), x)
chk("group_norm affine", lambda a: F.group_norm(a, 32, torch.ones(320, dtype=a.dtype, device=a.device), torch.zeros(320, dtype=a.dtype, device=a.device)), x)
chk("layer_norm", lambda a: F.layer_norm(a, (320,)), t3)
for M in (1, 2, 8, 16, 77, 4096):
    xm = torch.randn(M, 320); wm = torch.randn(1280, 320) * 0.05; bm = torch.randn(1280)
    chk(f"linear M={M}", lambda a, w, b: F.linear(a, w.to(a.dtype), b.to(a.dtype)), xm, wm, bm)
    chk(f"matmul view M={M}", lambda a, w: a @ w.to(a.dtype).t(), xm, wm)
    chk(f"addmm M={M}", lambda a, w, b: torch.addmm(b.to(a.dtype), a, w.to(a.dtype).t()), xm, wm, bm)
q = torch.randn(16, 4096, 40); k = torch.randn(16, 4096, 40)
chk("baddbmm attn scores", lambda q, k: torch.baddbmm(torch.empty(q.shape[0], q.shape[1], k.shape[1], dtype=q.dtype, device=q.device), q, k.transpose(1, 2), beta=0, alpha=0.158), q, k)
chk("bmm", lambda q, k: torch.bmm(q, k.transpose(1, 2)), q, k)
chk("softmax last", lambda a: a.softmax(dim=-1), torch.randn(16, 1024, 1024) * 3)
chk("sdpa", lambda a, b, c: F.scaled_dot_product_attention(a, b, c), q[None, :8], k[None, :8], k[None, :8])
chk("einsum", lambda a, b: torch.einsum("bid,bjd->bij", a, b), q, k)
chk("silu", F.silu, x); chk("gelu", F.gelu, t3); chk("mul/add", lambda a: a * 2 + 1, x)
chk("interp nearest", lambda a: F.interpolate(a, scale_factor=2.0, mode="nearest"), x)
chk("cat/chunk", lambda a: torch.cat(a.chunk(2, -1)[::-1], -1), t3)
chk("exp/cos/sin (timestep)", lambda a: torch.cat([torch.cos(a * torch.exp(-math.log(10000) * torch.arange(0, 160, dtype=a.dtype, device=a.device) / 160)), torch.sin(a * 0.01)], -1)[:, :320], t2[:, :1].repeat(1, 160))
chk("sum/mean/var", lambda a: torch.stack([a.sum(), a.mean(), a.var()]), x)
chk("cumsum/sqrt", lambda a: torch.sqrt(a.abs()).cumsum(-1), t2)
chk("avg_pool", lambda a: F.avg_pool2d(a, 2), x)
chk("randn-add", lambda a: a + torch.zeros_like(a), x)
chk("upcast attn (fp16 in, fp32 math)", lambda q, k: (q.float() @ k.float().transpose(-1, -2)).softmax(-1).to(q.dtype), q, k, dtypes=(torch.float16,))
print(f"checked {total} cases, BAD: {len(bad)}")
for r in bad:
    print("  BAD", r)
