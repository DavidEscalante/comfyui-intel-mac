"""Check PyTorch's scaled_dot_product_attention on MPS: correctness vs CPU and whether big sequences work.
Usage: venv/bin/python test-sdpa.py   (shapes mimic large DiT models: B=1, heads=16, head_dim=64)"""
import time, torch, torch.nn.functional as F
torch.manual_seed(0)
H, D = 16, 64
for L in (1024, 4096, 16384, 32768):
    for dt in (torch.float16,):
        q, k, v = (torch.randn(1, H, L, D, dtype=dt) for _ in range(3))
        try:
            t = time.time()
            out = F.scaled_dot_product_attention(q.to("mps"), k.to("mps"), v.to("mps"))
            torch.mps.synchronize(); dt_mps = time.time() - t
            # CPU reference on a slice of queries only (keeps it cheap): same keys/values
            n = 256
            ref = F.scaled_dot_product_attention(q[:, :, :n].float(), k.float(), v.float())
            err = (out[:, :, :n].float().cpu() - ref).abs().max().item() / ref.abs().max().item()
            print(f"L={L:6d} {str(dt)[6:]}  ok  rel_err={err:.2e}  {dt_mps:.2f}s  finite={bool(torch.isfinite(out).all())}")
        except Exception as e:
            print(f"L={L:6d} {str(dt)[6:]}  FAIL {str(e)[:100]}")
