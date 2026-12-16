"""Workarounds for PyTorch 2.7.1 MPS on AMD GPUs (Intel Mac / Hackintosh). Imported by run.sh before main.py.

1) Small-matmul bug: matmul/linear with fewer than 16 rows returns wrong values when the second operand is a
   transposed (non-contiguous) view, which is how F.linear passes its weight. Making the weight contiguous
   first gives correct results (torch 2.2.2 has the same bug for F.linear). Without this every image is noise.

2) "Invalid buffer size: 4.00 GB": on MPS ComfyUI reports free memory as all free system RAM (~100+ GB), so the
   chunked attention (attention_sub_quad / attention_split / VAE slice_attention) picks huge chunks whose score
   matrix exceeds Metal's ~4 GB single-buffer limit (seen with TripoSplat, ~32k tokens). We cap the free-memory
   figure those functions see; the largest buffer is then about cap/4 (default 8 GB -> 2 GB).
   Override with env COMFY_MPS_ATTN_FREE_GB.

3) "MPS backend out of memory (MPS allocated: 5.6 GB, other allocations: 23 GB, max allowed: 27 GB)": PyTorch's MPS
   allocator keeps freed buffers cached (e.g. 6.6 GB reserved after one 32k-token attention that only used 2.2 GB),
   and ComfyUI only empties the cache when models are loaded/unloaded. After a heavy KSampler the process sits at the
   limit (1.7 x the card's 16 GB) and the next node (RenderSplat) fails on a 256-byte allocation. We release the MPS
   cache after every node.

4) "view size is not compatible with input tensor's size and stride" in conv2d: ComfyUI's ImageUpscaleWithModel moves
   the image to MPS as a channels-last-strided view (movedim) and feeds tile slices of it to the model. On this
   build MPS conv2d fails on such strided inputs (ESRGAN/UltraSharp, RealPLKSR; SPAN models happen to copy first).
   We hand conv2d a contiguous copy when the input is neither contiguous nor channels_last-contiguous.

5) fp16 NaN in layer_norm: MPS layer_norm in float16 accumulates the variance in fp16, so any row with values above
   ~300 overflows (x^2 > 65504) and returns NaN (CPU and CUDA accumulate in fp32). FLUX.2 Klein's text stream has
   values up to 16384, so with --fp16-unet every image was pure noise. We run fp16 layer_norm in fp32 on MPS.
   rms_norm, group_norm and bf16 layer_norm are correct and left alone. Measured 2026-12-14.

6) int64 reductions abort the process: on this GPU, sum/prod/amin/amax/min/max/aminmax/any/all of an int64 tensor
   along any axis but the last kill Python with "MPSKernel ... unable to load function
   reduce_multiple_passes_axes_min_propagate_NaN ... Compiler encountered an internal error" (Metal compiler bug).
   Along the last axis, over the whole tensor, or for bool/int8/16/32 inputs they work at every size tried. Hit by
   "Extract Mesh from Splat" (remesh.py: block.amin(0)). We move the reduced axes to the end, flatten them into one
   and reduce that, all on the GPU. Measured 2026-12-14.

7) Sorting is unreliable: MPS sort/argsort return wrong orders at random, about 1 call in 300 at 1,000 elements and
   about half the calls at 600,000 (then with impossible, even negative, indices), for every dtype; integer sorts
   return wrong *values* every time. Everything built on sort inherits it: unique (886,787 "unique" keys instead of
   512,005 in "Extract Mesh from Splat", which then hands qhull garbage and stalls), topk, median, quantile.
   We run these on the CPU and move the result back. unique_consecutive, searchsorted and kthvalue were correct.
   Measured 2026-12-14.

8) torch.linalg.inv leaks: each call on 262,144 3x3 matrices adds about 7-8 GB of GPU memory that is never freed
   (empty_cache does not help), so "Render Splat" ran out of memory after a few views. 2x2 and 3x3 inverses are
   computed in closed form on the GPU (the adjugate over the determinant); other sizes go through the CPU.
   Measured 2026-12-14.

9) Render Splat chunk padding (see the code below).

10) Matrix products, wider than fix 1: with an inner size above 128 the GPU returns wrong values (relative error
    about 0.5-0.8) when the result has fewer than 16 columns, in every layout and in fp16 too, and when it has fewer
    than 16 rows and the right operand is a transposed view. This hits F.linear with fewer than 16 outputs (fix 1
    only covered fewer than 16 rows), @ / matmul / mm / bmm / addmm / baddbmm / mv, and einsum (which calls bmm
    inside ATen, so it is wrapped on its own). We zero-pad the result to 16 columns and slice, or make the right
    operand contiguous. With an inner size of 128 or less every shape tried was correct. Found porting DiffLocks,
    measured 2026-12-16.

11) masked_select with a mask that must be broadcast (e.g. an (N,1) mask on (N,2) data) returns wrong values. Both
    are broadcast to one shape first. Measured 2026-12-16.

12) grid_sample with a non-contiguous input returns wrong values, and the wrong graph is then cached for that
    shape, so later contiguous calls of the same shape are wrong too. Inputs are made contiguous first.
    Measured 2026-12-16.
"""
import importlib.abc
import importlib.util
import math
import os
import sys

import torch
import torch.nn.functional as F

# ---- 10) matrix products with few rows or columns (also the helpers fix 1 uses) -----------------------------------
MIN_ROWS = 16      # fewer result rows or columns than this can be wrong ...
MAX_SAFE_K = 128   # ... but only when the inner (contracted) size is above this
_matmul = torch.matmul


def _is_mps(*ts):
    return any(isinstance(t, torch.Tensor) and t.device.type == "mps" for t in ts)


def _mm_fix_kind(a, b):
    """'pad', 'contig' or None for a (..., M, K) @ b (..., K, N); 1-D a or b allowed."""
    if not (isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor)) or not _is_mps(a, b):
        return None
    if a.dim() == 0 or b.dim() == 0 or a.shape[-1] <= MAX_SAFE_K:
        return None
    m = 1 if a.dim() == 1 else a.shape[-2]
    n = 1 if b.dim() == 1 else b.shape[-1]
    if n < MIN_ROWS:
        return "pad"
    if m < MIN_ROWS and b.dim() >= 2 and not b.is_contiguous():
        return "contig"
    return None


def _mps_mm(orig, a, b):
    """orig(a, b), or an equivalent torch.matmul that avoids the MPS wrong-result cases."""
    kind = _mm_fix_kind(a, b)
    if kind is None:
        return orig(a, b)
    a2 = a.unsqueeze(-2) if a.dim() == 1 else a
    b2 = b.unsqueeze(-1) if b.dim() == 1 else b
    if kind == "pad":
        n = b2.shape[-1]
        pad = b2.new_zeros(*b2.shape[:-1], MIN_ROWS - n)
        out = _matmul(a2, torch.cat([b2, pad], -1))[..., :n].contiguous()
    else:
        out = _matmul(a2, b2.contiguous())
    if b.dim() == 1:
        out = out.squeeze(-1)
    if a.dim() == 1:
        out = out.squeeze(-2)
    return out


def _wrap_mm(owner, name, orig_fn=None):
    orig = orig_fn or getattr(owner, name)

    def op(a, b, *args, **kwargs):
        if args or kwargs:
            return orig(a, b, *args, **kwargs)
        return _mps_mm(orig, a, b)

    op.__name__ = name
    op.__doc__ = orig.__doc__
    setattr(owner, name, op)


for _owner, _names in ((torch, ("matmul", "mm", "bmm", "mv")),
                       (torch.Tensor, ("matmul", "mm", "bmm", "mv", "__matmul__"))):
    for _n in _names:
        _wrap_mm(_owner, _n)
_rmatmul = torch.Tensor.__rmatmul__
torch.Tensor.__rmatmul__ = lambda self, other: _mps_mm(_matmul, other, self) if isinstance(other, torch.Tensor) else _rmatmul(self, other)


def _wrap_add_mm(owner, name):
    orig = getattr(owner, name)

    def op(input, a, b, *, beta=1, alpha=1, **kwargs):
        if kwargs or _mm_fix_kind(a, b) is None:
            return orig(input, a, b, beta=beta, alpha=alpha, **kwargs)
        prod = _mps_mm(_matmul, a, b)
        if alpha != 1:
            prod = prod * alpha
        return prod if beta == 0 else (input if beta == 1 else input * beta) + prod

    op.__name__ = name
    op.__doc__ = orig.__doc__
    setattr(owner, name, op)


for _owner in (torch, torch.Tensor):
    for _n in ("addmm", "baddbmm"):
        if hasattr(_owner, _n):
            _wrap_add_mm(_owner, _n)

_einsum = torch.einsum
_LETTERS = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"


def _einsum2(eq, x, y):
    """Two-operand einsum as permute + reshape + (fixed) batched matmul. Returns None if it can't."""
    eq = eq.replace(" ", "")
    if "->" not in eq:
        return None
    lhs, out = eq.split("->")
    ins = lhs.split(",")
    if len(ins) != 2:
        return None
    if "..." in eq:  # spell the ellipsis out with unused letters, right-aligned like broadcasting
        free = "".join(c for c in _LETTERS if c not in eq)
        counts = [t.dim() - len(s.replace("...", "")) if "..." in s else 0 for s, t in zip(ins, (x, y))]
        if min(counts) < 0:
            return None
        ell = free[:max(counts)]
        ins = [s.replace("...", ell[len(ell) - k:] if k else "") for s, k in zip(ins, counts)]
        out = out.replace("...", ell)
    sx, sy = ins
    if len(set(sx)) != len(sx) or len(set(sy)) != len(sy) or len(set(out)) != len(out):
        return None  # diagonals etc.: leave to torch
    if len(sx) != x.dim() or len(sy) != y.dim():
        return None
    # indices only in one operand and not in the output are summed away first
    keep_x = [c for c in sx if c in sy or c in out]
    keep_y = [c for c in sy if c in sx or c in out]
    if len(keep_x) != len(sx):
        x = x.sum([i for i, c in enumerate(sx) if c not in keep_x])
    if len(keep_y) != len(sy):
        y = y.sum([i for i, c in enumerate(sy) if c not in keep_y])
    sx, sy = "".join(keep_x), "".join(keep_y)
    size = {**{c: x.shape[i] for i, c in enumerate(sx)}, **{c: y.shape[i] for i, c in enumerate(sy)}}
    for c in set(sx) & set(sy):
        if x.shape[sx.index(c)] != y.shape[sy.index(c)]:
            return None  # broadcasting a shared index: leave to torch
    batch = [c for c in out if c in sx and c in sy]
    left = [c for c in sx if c not in sy]
    right = [c for c in sy if c not in sx]
    contr = [c for c in sx if c in sy and c not in out]
    if any(c not in sx and c not in sy for c in out):
        return None
    if math.prod(size[c] for c in contr) <= MAX_SAFE_K:
        return None  # safe size: torch's own einsum is fine
    xb = x.permute([sx.index(c) for c in batch + left + contr])
    yb = y.permute([sy.index(c) for c in batch + contr + right])
    B = math.prod(size[c] for c in batch)
    M = math.prod(size[c] for c in left)
    K = math.prod(size[c] for c in contr)
    N = math.prod(size[c] for c in right)
    if M >= MIN_ROWS and N >= MIN_ROWS:
        return None  # not a wrong-result shape: torch's own einsum is fine
    r = _mps_mm(_matmul, xb.reshape(B, M, K), yb.reshape(B, K, N))
    r = r.reshape([size[c] for c in batch + left + right])
    return r.permute([(batch + left + right).index(c) for c in out])


def einsum(*args):
    if len(args) == 3 and isinstance(args[0], str) and _is_mps(args[1], args[2]):
        r = _einsum2(args[0], args[1], args[2])
        if r is not None:
            return r
    elif len(args) == 2 and isinstance(args[0], str) and isinstance(args[1], (list, tuple)) and len(args[1]) == 2 \
            and _is_mps(*args[1]):
        r = _einsum2(args[0], *args[1])
        if r is not None:
            return r
    return _einsum(*args)


einsum.__doc__ = _einsum.__doc__
torch.einsum = einsum

# ---- 1) small-matmul fix, and 10) for layers with few outputs ------------------------------------------------------
_linear = F.linear


def linear(input, weight, bias=None):
    if (input.device.type == "mps" and input.dim() >= 1 and weight.dim() == 2
            and (math.prod(input.shape[:-1]) < MIN_ROWS or weight.shape[0] < MIN_ROWS)):
        out = _mps_mm(_matmul, input, weight.t())
        return out if bias is None else out + bias
    return _linear(input, weight, bias)


F.linear = linear
torch.nn.functional.linear = linear

# ---- 11) masked_select with a broadcast mask -----------------------------------------------------------------------
_masked_select = torch.masked_select
_t_masked_select = torch.Tensor.masked_select


def _ms_args(input, mask):
    if isinstance(input, torch.Tensor) and input.device.type == "mps" and input.shape != mask.shape:
        input, mask = torch.broadcast_tensors(input, mask)
        return input.contiguous(), mask.contiguous()
    return input, mask


def masked_select(input, mask, *args, **kwargs):
    return _masked_select(*_ms_args(input, mask), *args, **kwargs)


torch.masked_select = masked_select
torch.Tensor.masked_select = lambda self, mask: _t_masked_select(*_ms_args(self, mask))

# ---- 12) grid_sample on non-contiguous inputs ----------------------------------------------------------------------
_grid_sample = F.grid_sample


def grid_sample(input, grid, *args, **kwargs):
    if input.device.type == "mps":
        input, grid = input.contiguous(), grid.contiguous()
    return _grid_sample(input, grid, *args, **kwargs)


F.grid_sample = grid_sample

# ---- 4) conv2d on strided MPS views ------------------------------------------------------------------------------
_conv2d = F.conv2d


def conv2d(input, *args, **kwargs):
    if (input.device.type == "mps" and not input.is_contiguous()
            and not input.is_contiguous(memory_format=torch.channels_last)):
        input = input.contiguous()
    return _conv2d(input, *args, **kwargs)


F.conv2d = conv2d

# ---- 5) fp16 layer_norm overflow on MPS --------------------------------------------------------------------------
_layer_norm = F.layer_norm


def layer_norm(input, normalized_shape, weight=None, bias=None, eps=1e-5):
    if input.device.type == "mps" and input.dtype == torch.float16:
        return _layer_norm(input.float(), normalized_shape,
                           None if weight is None else weight.float(),
                           None if bias is None else bias.float(), eps).to(torch.float16)
    return _layer_norm(input, normalized_shape, weight, bias, eps)


F.layer_norm = layer_norm

# ---- 6) int64 reductions along a non-last axis --------------------------------------------------------------------
_INT64_REDUCTIONS = ("sum", "nansum", "prod", "amin", "amax", "min", "max", "aminmax", "any", "all")
_SINGLE_DIM = {"prod", "min", "max"}  # these take one int dim, positionally


def _needs_int64_fix(x, dim):
    if not isinstance(x, torch.Tensor) or x.device.type != "mps" or x.dtype != torch.int64 or x.dim() < 2:
        return False
    if dim is None or isinstance(dim, torch.Tensor):
        return False
    dims = (dim,) if isinstance(dim, int) else tuple(dim)
    if not dims or not all(isinstance(d, int) for d in dims):
        return False
    nd = x.dim()
    dims = sorted({d % nd for d in dims})
    if len(dims) == nd:  # whole tensor: works
        return False
    return dims != list(range(nd - len(dims), nd))  # only the trailing axes: works as is


def _int64_reduce(orig, name, x, dim, keepdim, extra):
    nd = x.dim()
    dims = sorted({d % nd for d in ((dim,) if isinstance(dim, int) else tuple(dim))})
    keep = [d for d in range(nd) if d not in dims]
    y = x.permute(*keep, *dims).contiguous()
    y = y.reshape(*[x.shape[d] for d in keep], -1)
    out = orig(y, -1, False, **extra) if name in _SINGLE_DIM else orig(y, dim=-1, keepdim=False, **extra)
    if not keepdim:
        return out

    def expand(t):
        for d in dims:
            t = t.unsqueeze(d)
        return t

    if isinstance(out, torch.Tensor):
        return expand(out)
    return type(out)(tuple(expand(t) for t in out))  # (values, indices) / (min, max) named tuples


def _wrap_reduction(owner, name):
    orig = getattr(owner, name)

    def reduction(input, *args, **kwargs):
        dim = kwargs.get("dim", args[0] if args and not isinstance(args[0], (torch.Tensor, torch.dtype)) else None)
        if "out" not in kwargs and _needs_int64_fix(input, dim):
            keepdim = kwargs.get("keepdim", args[1] if len(args) > 1 and isinstance(args[1], bool) else False)
            extra = {k: v for k, v in kwargs.items() if k == "dtype"}
            return _int64_reduce(orig, name, input, dim, keepdim, extra)
        return orig(input, *args, **kwargs)

    reduction.__name__ = name
    reduction.__doc__ = orig.__doc__
    setattr(owner, name, reduction)


for _owner in (torch, torch.Tensor):
    for _r in _INT64_REDUCTIONS:
        if hasattr(_owner, _r):
            _wrap_reduction(_owner, _r)

# ---- 7) sort and everything built on it, on the CPU ----------------------------------------------------------------
_SORT_OPS = ("sort", "argsort", "msort", "topk", "median", "nanmedian", "quantile", "nanquantile", "unique", "mode")


def _to(obj, device):
    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    if isinstance(obj, tuple) and hasattr(obj, "_fields"):  # torch.return_types named tuples
        return type(obj)(tuple(_to(x, device) for x in obj))
    if isinstance(obj, (tuple, list)):
        return type(obj)(_to(x, device) for x in obj)
    return obj


def _on_mps(args, kwargs):
    for a in (*args, *kwargs.values()):
        if isinstance(a, torch.Tensor) and a.device.type == "mps":
            return a.device
    return None


def _wrap_sort(owner, name):
    orig = getattr(owner, name)

    def op(*args, **kwargs):
        dev = None if "out" in kwargs else _on_mps(args, kwargs)
        if dev is None:
            return orig(*args, **kwargs)
        return _to(orig(*_to(args, "cpu"), **_to(kwargs, "cpu")), dev)

    op.__name__ = name
    op.__doc__ = orig.__doc__
    setattr(owner, name, op)


for _owner in (torch, torch.Tensor):
    for _s in _SORT_OPS:
        if hasattr(_owner, _s):
            _wrap_sort(_owner, _s)

# ---- 8) matrix inverse: closed form for 2x2/3x3 on the GPU, CPU otherwise ---------------------------------------
def _small_inv(a):
    if a.shape[-1] == 2:
        p, q, r, s = a[..., 0, 0], a[..., 0, 1], a[..., 1, 0], a[..., 1, 1]
        det = p * s - q * r
        adj = torch.stack([torch.stack([s, -q], -1), torch.stack([-r, p], -1)], -2)
        return adj / det[..., None, None]
    a00, a01, a02 = a[..., 0, 0], a[..., 0, 1], a[..., 0, 2]
    a10, a11, a12 = a[..., 1, 0], a[..., 1, 1], a[..., 1, 2]
    a20, a21, a22 = a[..., 2, 0], a[..., 2, 1], a[..., 2, 2]
    c00 = a11 * a22 - a12 * a21
    c01 = a02 * a21 - a01 * a22
    c02 = a01 * a12 - a02 * a11
    c10 = a12 * a20 - a10 * a22
    c11 = a00 * a22 - a02 * a20
    c12 = a02 * a10 - a00 * a12
    c20 = a10 * a21 - a11 * a20
    c21 = a01 * a20 - a00 * a21
    c22 = a00 * a11 - a01 * a10
    det = a00 * c00 + a01 * c10 + a02 * c20
    adj = torch.stack([torch.stack([c00, c01, c02], -1),
                       torch.stack([c10, c11, c12], -1),
                       torch.stack([c20, c21, c22], -1)], -2)
    return adj / det[..., None, None]


def _wrap_inv(owner, name, ex=False):
    orig = getattr(owner, name)

    def op(A, *args, **kwargs):
        if not (isinstance(A, torch.Tensor) and A.device.type == "mps") or "out" in kwargs or args:
            return orig(A, *args, **kwargs)
        if A.dim() >= 2 and A.shape[-1] == A.shape[-2] and A.shape[-1] in (2, 3) and A.dtype in (torch.float32, torch.float16, torch.bfloat16):
            # half inputs are inverted in float32, then cast back
            r = _small_inv(A.float()).to(A.dtype)
            if ex:
                return torch.return_types.linalg_inv_ex((r, torch.zeros(A.shape[:-2], dtype=torch.int32, device=A.device)))
            return r
        return _to(orig(A.cpu(), **kwargs), A.device)

    op.__name__ = name
    op.__doc__ = orig.__doc__
    setattr(owner, name, op)


_wrap_inv(torch.linalg, "inv")
_wrap_inv(torch.linalg, "inv_ex", ex=True)
_wrap_inv(torch, "inverse")
_wrap_inv(torch.Tensor, "inverse")

# ---- 2) cap the free-memory figure seen by chunked attention on MPS ---------------------------------------------
ATTN_FREE_CAP = int(float(os.environ.get("COMFY_MPS_ATTN_FREE_GB", "8")) * 1024 ** 3)
ATTN_CALLERS = {"attention_sub_quad", "attention_split", "slice_attention"}


def _patch_model_management(mm):
    orig = mm.get_free_memory

    def get_free_memory(dev=None, torch_free_too=False):
        res = orig(dev, torch_free_too)
        if getattr(dev, "type", None) == "mps" and sys._getframe(1).f_code.co_name in ATTN_CALLERS:
            if torch_free_too:
                return min(res[0], ATTN_FREE_CAP), min(res[1], ATTN_FREE_CAP)
            return min(res, ATTN_FREE_CAP)
        return res

    mm.get_free_memory = get_free_memory


def _patch_execution(ex):
    orig = ex.execute

    async def execute(*args, **kwargs):
        try:
            return await orig(*args, **kwargs)
        finally:
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()

    ex.execute = execute


# ---- 9) Render Splat: fixed chunk sizes so Metal compiles each kernel once ------------------------------------------
_SPLAT_EDITS = [
    ("    pstack = torch.stack(common + ([s02, s12, mux_o, muy_o, muz_o] if is_ortho else [simu0, simu1, simu2, musimu]))\n",
     "    pstack = torch.stack(common + ([s02, s12, mux_o, muy_o, muz_o] if is_ortho else [simu0, simu1, simu2, musimu]))\n"
     "    _pad = max(2048, 10_000_000 // grids[0][0].shape[0]) if pstack.device.type == 'mps' else 0  # [mps_fix 9]\n"
     "    if _pad:  # zero splats past the end, so every chunk can be read at a padded size\n"
     "        pstack = torch.cat([pstack, pstack.new_zeros(pstack.shape[0], _pad)], 1)\n"
     "        rgb = torch.cat([rgb, rgb.new_zeros(_pad, 3)])\n"
     "        zc_o = torch.cat([zc_o, zc_o.new_zeros(_pad)]) if zc_o is not None else None\n"
     "        nrm_o = torch.cat([nrm_o, nrm_o.new_zeros(_pad, 3)]) if nrm_o is not None else None\n"
     "        _rows = torch.arange(_pad)\n"),
    ("                hi = min(lo + ch, r_hi)\n"
     "                idx, alpha = splat(lo, hi, ox, oy)\n",
     "                hi = min(lo + ch, r_hi)\n"
     "                if _pad:  # [mps_fix 9] round the chunk up to a power of two; the extra rows get alpha 0\n"
     "                    _real = hi - lo\n"
     "                    hi = lo + min(ch, max(256, 1 << (_real - 1).bit_length()))\n"
     "                    idx, alpha = splat(lo, hi, ox, oy)\n"
     "                    alpha = alpha * (_rows[: hi - lo] < _real).to(alpha.device)[:, None]\n"
     "                else:\n"
     "                    idx, alpha = splat(lo, hi, ox, oy)\n"),
]


def _patch_gaussian_splat(gs):
    import inspect
    import textwrap
    try:
        src = textwrap.dedent(inspect.getsource(gs._render_gaussian))
    except (OSError, TypeError, AttributeError):
        return
    for old, new in _SPLAT_EDITS:
        if src.count(old) != 1:
            print("mps_fix: Render Splat changed upstream, chunk-size patch (9) not applied", file=sys.stderr)
            return
        src = src.replace(old, new)
    exec(compile(src, inspect.getsourcefile(gs) or "<nodes_gaussian_splat>", "exec"), gs.__dict__)


_PATCHES = {"comfy.model_management": _patch_model_management, "execution": _patch_execution,
            "comfy_extras.nodes_gaussian_splat": _patch_gaussian_splat}


class _PatchHook(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name not in _PATCHES:
            return None
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(name)
        finally:
            sys.meta_path.insert(0, self)
        orig_exec = spec.loader.exec_module

        def exec_module(module):
            orig_exec(module)
            _PATCHES[name](module)

        spec.loader.exec_module = exec_module
        return spec


for _name, _patch in _PATCHES.items():
    if _name in sys.modules:
        _patch(sys.modules[_name])
sys.meta_path.insert(0, _PatchHook())
