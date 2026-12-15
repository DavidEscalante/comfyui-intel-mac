"""Reproduce 'Invalid buffer size: 4.00 GB' with ComfyUI's own chunked attention at ~32k tokens (TripoSplat-like).
Run from ~/ComfyUI:  venv/bin/python <skill>/scripts/test-attention-limit.py [--with-fix]
Without --with-fix it should fail on an affected setup; with it, it should pass and match a CPU reference slice."""
import sys, time
sys.path.insert(0, ".")
if "--with-fix" in sys.argv:
    import mps_fix  # noqa: F401
import torch
import comfy.model_management as mm
from comfy.ldm.modules.attention import attention_sub_quad

L, H, D = 32768, 16, 64
torch.manual_seed(0)
q, k, v = (torch.randn(1, L, H * D, dtype=torch.float16) for _ in range(3))
dev = mm.get_torch_device()
print("device", dev, "fix loaded:", "--with-fix" in sys.argv)
try:
    t = time.time()
    out = attention_sub_quad(q.to(dev), k.to(dev), v.to(dev), heads=H)
    torch.mps.synchronize()
    n = 64  # CPU reference for the first n queries
    qh, kh, vh = (x.view(1, L, H, D).transpose(1, 2).float() for x in (q, k, v))
    ref = torch.nn.functional.scaled_dot_product_attention(qh[:, :, :n], kh, vh).transpose(1, 2).reshape(1, n, H * D)
    err = ((out[:, :n].float().cpu() - ref).abs().max() / ref.abs().max()).item()
    print(f"OK  {time.time()-t:.1f}s  rel_err_vs_cpu={err:.2e}  finite={bool(torch.isfinite(out).all())}")
except Exception as e:
    print("FAIL:", str(e)[:120])
