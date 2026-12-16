---
name: comfyui-intel-mac
description: Install, run, repair or move ComfyUI (or AUTOMATIC1111 Stable Diffusion WebUI) on an Intel Mac / Hackintosh with an AMD GPU (tested: i9-10900KF + RX 6950 XT, macOS 15.7, 2026-11). Use when the user wants ComfyUI (or any PyTorch/MPS workload) on an Intel Mac, on a new computer, after a reinstall, or when ComfyUI images come out as pure noise, torch is missing/old, or ComfyUI crashes at startup with custom_op / comfy_kitchen / torchvision errors.
---

# ComfyUI on Intel Mac + AMD GPU (MPS)

Result of a working session on 2026-11-05. SD 1.5, 512x512, 20 steps, euler: ~10 s on the GPU (167 s CPU).

## Why this is not just `pip install`
1. **No official PyTorch for Intel Macs past 2.2.2.** Current ComfyUI needs torch >= 2.7 (`comfy_kitchen` uses `torch.library.custom_op` with `list[int]` args; 2.6 is not enough). So torch must be **built from source** (v2.7.1).
2. **No Xcode needed.** Only Command Line Tools; no `metal` compiler. 2.7.1 compiles its Metal shaders at runtime, so it builds fine. Newer versions (2.8+) may want the offline metal compiler: untested.
3. **torchvision must match** (0.22.1, built from source too). The pip one (0.17.x) crashes with `operator torchvision::nms does not exist`.
4. **MPS bug on AMD GPUs in torch 2.7.1**: matmul / `F.linear` with fewer than 16 rows and a transposed (non-contiguous) second operand returns wrong values (40-80% off). Official 2.2.2 has it too, for `F.linear` (plain `x @ w.t()` is fine there, which is why an early check wrongly looked clean). ComfyUI's UNet timestep layers hit it, so every GPU image is **pure colourful noise** (CPU output is fine). Fixed by `scripts/mps_fix.py`, which wraps `F.linear` to make the weight contiguous when rows < 16.
5. **`RuntimeError: Invalid buffer size: 4.00 GB` (or 8/32 GB) in KSampler** (seen with TripoSplat, ~32k tokens): Metal can't allocate one buffer > ~4 GB, and on MPS ComfyUI reports ALL free system RAM as free memory, so its chunked attention (`attention_sub_quad` / `attention_split` / VAE `slice_attention`) picks chunks whose score matrix is too big. PyTorch's SDPA (`--use-pytorch-cross-attention`) does NOT help: it also builds the full matrix (fails above ~11k tokens at 16 heads). Fixed in `mps_fix.py` part 2, which caps the free-memory figure those three functions see to 8 GB (env `COMFY_MPS_ATTN_FREE_GB` to change), so the biggest buffer is ~2 GB. Reproduce/verify with `scripts/test-attention-limit.py` (run from ~/ComfyUI, with and without `--with-fix`). Cost: ~4.9 s per attention call at 32k tokens; measured TripoSplat sampling = 20 steps in 5 min 16 s (~16 s/step), far better than the 2 min/step first estimated.
6. **`MPS backend out of memory (MPS allocated: 5.6 GB, other allocations: 23 GB, max allowed: 27 GB)`** on a later node (seen in RenderSplat right after TripoSplat sampling, failing on a 256-byte allocation): PyTorch's MPS allocator keeps freed buffers cached and ComfyUI only calls `empty_cache` when loading/unloading models, so a heavy sampler leaves the process at the limit (1.7 x the card's 16 GB = 27 GB). Fixed in `mps_fix.py` part 3: `torch.mps.empty_cache()` after every node (wraps `execution.execute`). Do NOT use `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.0` (disables the limit, risks a system hang). `PYTORCH_MPS_PREFER_METAL=1` does NOT fix it (only `mm`, and is 5x slower).

## Procedure
Prereqs: Command Line Tools (`xcode-select --install`), `git`, `uv` (`curl -LsSf https://astral.sh/uv/install.sh | sh`), Python 3.11 reachable by uv, ~15 GB free disk, 16 GB+ RAM.

1. **Check the GPU**: `system_profiler SPDisplaysDataType | grep -E "Chipset|Metal|VRAM"`: must say Metal: Supported.
2. **Build torch** (20-60 min; run in background, log to a file):
   `nohup ~/.claude/skills/comfyui-intel-mac/scripts/build-torch.sh > ~/pytorch-intel-build.log 2>&1 &`
   Success = last line `BUILD_DONE` and `~/pytorch-intel/pytorch27/dist/torch-2.7.1-cp311-cp311-macosx_15_0_x86_64.whl`. (~75 MB)
3. **Build torchvision**: `scripts/build-torchvision.sh` -> `~/pytorch-intel/vision/dist/torchvision-0.22.1-*.whl`
4. **Install ComfyUI**: `scripts/install-comfyui.sh` (installs to `~/ComfyUI` with its own venv, wheels, requirements minus torch/torchvision/torchaudio/comfy-angle, the MPS fix and `run.sh`). Pass a directory as argument if the wheels live elsewhere.
5. **Models**: put `.safetensors` in `~/ComfyUI/models/checkpoints` (symlinks are fine). Do not download models without asking the user.
6. **Run**: `~/ComfyUI/run.sh`, open http://127.0.0.1:8188. Expect these harmless messages: `Torch already imported` warning (the fix file imports torch first), `comfy_angle` traceback (optional GLSL node, no Intel wheel), "Total VRAM 131072 MB" (ComfyUI thinks RAM is VRAM, hence `--lowvram`).
7. **Verify** (do both, don't trust "it starts"):
   - `~/ComfyUI/venv/bin/python scripts/test-small-matmul.py` tests raw torch (the fix is NOT loaded by it). On the affected build the `x @ w.t() (view)` and `F.linear` rows show ~0.4-0.7 for M1..M15 and ~1e-7 at M16; the `contiguous` row is always ~1e-7. If a rebuilt/newer torch shows ~1e-7 everywhere, the bug is gone and `mps_fix.py` is unnecessary.
   - Generate one image through the UI or API and **look at it**. Noise = fix not loaded (launched `main.py` directly instead of `run.sh`) or a different broken op.

## Stable Diffusion WebUI (AUTOMATIC1111) on the same machine
Easier than ComfyUI: no source build. Uses the official torch 2.2.2 + torchvision 0.17.2 wheels in a Python 3.10 venv (A1111's own Intel-Mac preset uses torch 2.1.2). Run `automatic1111/install-webui.sh`, then `~/stable-diffusion-webui/run.sh` (http://127.0.0.1:7860). Installed 2026-11-22, `dev` branch (v1.10.1).
- **The same noise bug hits it** (even on torch 2.2.2): `F.linear` with <16 rows. `automatic1111/mps_linear_fix.py` fixes it and `run.sh` loads it first. Verified: SD 1.5 512x512, 20 steps, Euler: 7.3 s warm (first image ~20-40 s), correct image.
- Flags are A1111's own macOS defaults: `--upcast-sampling --no-half-vae --use-cpu interrogate`, `PYTORCH_ENABLE_MPS_FALLBACK=1`.
- First start hashes every checkpoint (minutes for many/large files). With output redirected to a file, Python buffers the log: use `python -u` (run.sh does) or poll `curl http://127.0.0.1:7860/`.
- Link existing checkpoints instead of copying (`ln -s`). Only SD 1.x/2.x/SDXL; no Flux/Z-Image/3D models (use ComfyUI for those).
- `automatic1111/test-mps-ops.py` compares ~77 op cases on MPS vs CPU; run it when a new torch shows noise again.
- Needs Python 3.10 (`uv venv -p 3.10` fetches it); old pinned deps (gradio 3.41.2, transformers 4.30.2), hence its own venv.

## Mac apps (both tools)
`mac-app/build.sh` builds `Stable Diffusion.app` and `ComfyUI.app` into `/Applications/Claude Apps` (`build.sh webui|comfyui [folder]` for one). One Swift/WKWebView source; the `AppKind` Info.plist key picks the tool. Each runs the tool's `run.sh`, shows the UI in its own window, stops the server on quit (also after Force Quit), warns when something is generating, and only connects (without stopping) when a server already listens on its port. Logs: `~/Library/Logs/ComfyUI.log`, `~/Library/Logs/Stable Diffusion WebUI.log`. Rebuild after editing `main.swift`; `run.sh` changes need no rebuild. An app keeps its own browser storage, so unsaved ComfyUI tabs from Safari/Chrome do not appear there (saved workflows do).

**ComfyUI-Manager restart**: it re-runs plain `main.py`, skipping `run.sh` and so `mps_fix.py` (noise images). `install-comfyui.sh` therefore adds `custom_nodes/mps_fix_loader/prestartup_script.py` (`import mps_fix`), which loads the fix however ComfyUI starts.

## Moving to another computer
- The built wheels are portable only to **x86_64 macOS 15+ with Python 3.11**. Copy the two `.whl` files (~76 MB total) and run `install-comfyui.sh <dir-with-wheels>`; skip steps 2-3. Back them up (e.g. to the cuby server / Seafile) so they never need rebuilding.
- Different macOS/Python or Apple Silicon: Apple Silicon does NOT need any of this (official wheels + `pip install torch torchvision`, and the small-matmul bug is not known there). Re-run the build for a different Python/macOS.

## Build failures seen and their fixes (all already baked into the scripts)
| Symptom | Cause / fix |
|---|---|
| `Compatibility with CMake < 3.5 has been removed` (protobuf) | CMake 4.x: `CMAKE_POLICY_VERSION_MINIMUM=3.5` |
| `variable length arrays ... [-Werror,-Wvla-cxx-extension]` in fbgemm | clang 21: `USE_FBGEMM=0`, `-Wno-error` |
| Flags changed but same error | stale CMake cache: `rm -rf pytorch27/build` then rebuild |
| `Machine can not compile metal shaders` | warning only (no Xcode); fine on 2.7.1 |
| torchvision `No module named 'pkg_resources'` | `setuptools<81` |
| `comfy-angle` unsatisfiable on install | no Intel-Mac wheel; filter it from requirements |
| `view size is not compatible with input tensor's size and stride` in ImageUpscaleWithModel (ESRGAN/UltraSharp, RealPLKSR; SPAN models work) | MPS conv2d fails on the strided tile slices of the movedim'd image: `mps_fix.py` part 4 hands conv2d a contiguous copy (2026-12-09). Restart ComfyUI after updating the fix |
| Pure-noise images only with fp16 (`--fp16-unet`, or a model loaded in fp16), e.g. FLUX.2 Klein; bf16 works but is ~4x slower | MPS `F.layer_norm` in float16 accumulates the variance in fp16 and returns NaN once values pass ~300 (Klein's text stream reaches 16384); ComfyUI's `nan_to_num` then hides the NaN and the sampler draws noise. `mps_fix.py` part 5 runs fp16 layer_norm in fp32 (2026-12-14). Klein 4B at 1 MP, 4 steps: bf16 116 s, fp16 30 s, same look. Restart ComfyUI after updating the fix |
| Python dies with `MPSKernel ... unable to load function reduce_multiple_passes_axes_min_propagate_NaN ... Compiler encountered an internal error` (e.g. "Extract Mesh from Splat") | Metal compiler bug: int64 sum/prod/min/max/amin/amax/aminmax/any/all along any axis but the last. `mps_fix.py` part 6 moves the reduced axes to the end and reduces there, still on the GPU (870 cases vs CPU, 0 failures; 2026-12-14) |
| Wrong or garbage results from anything that sorts on MPS; "Extract Mesh from Splat" stuck for many minutes in scipy Delaunay (qhull) | MPS sort/argsort are wrong at random (about 1 call in 300 at 1k elements, half the calls at 600k, sometimes negative indices; integer sorts always return wrong values), and unique/topk/median/quantile inherit it (unique found 886,787 keys instead of 512,005, which fed qhull garbage). `mps_fix.py` part 7 runs sort, argsort, msort, topk, median, nanmedian, quantile, nanquantile, unique and mode on the CPU (2026-12-14) |
| `MPS backend out of memory` in "Render Splat" after a few views, with only a few hundred MB allocated by torch | `torch.linalg.inv` on MPS leaks about 7-8 GB per call on 262k 3x3 matrices (never freed, empty_cache does not help). `mps_fix.py` part 8 inverts 2x2/3x3 in closed form on the GPU and other sizes on the CPU. solve/det/cholesky were not checked for the same leak (2026-12-14) |
| "Render Splat" (or anything else) as slow on the GPU as on the CPU; a `sample` of the process shows `MPSGraphExecutable specializedModuleWithDevice` | MPSGraph compiles a new kernel for every new tensor shape. Render Splat feeds chunks of ever-different length: `mps_fix.py` part 9 pads them to powers of two (source patch applied through the import hook; prints a warning and skips itself if upstream changes the code). 1536 px view: 91 s -> 5 s, bit-identical output. Code that changes shapes all the time (Extract Mesh from Splat, the BVH ray walk in Bake Texture From Views) stays faster on the CPU (2026-12-14) |
| Wrong numbers (no error) from a layer with fewer than 16 outputs, or from `@` / matmul / mm / bmm / addmm / baddbmm / mv / einsum | With an inner size above 128, MPS returns values 50-80% off when the result has fewer than 16 columns (any layout, fp16 too), or fewer than 16 rows with a transposed right operand. Part 1 only covered `F.linear` with few rows. `mps_fix.py` part 10 zero-pads the result to 16 columns and slices, or makes the right operand contiguous; einsum is rewritten as permute + batched matmul for those shapes only. Inner size 128 or less was correct everywhere. SD 1.5 image bit-identical and same speed with it (17-18 s). Found porting DiffLocks (2026-12-16) |
| Wrong values from `masked_select` when the mask is broadcast (e.g. (N,1) mask on (N,2) data) | `mps_fix.py` part 11 broadcasts both to one shape first (2026-12-16) |
| Wrong `grid_sample` results, even for contiguous inputs, after a strided input of the same shape was used once | MPSGraph caches the wrong graph per shape. `mps_fix.py` part 12 makes the input and grid contiguous; the fix must be loaded before the first call (2026-12-16) |
| `RuntimeError: Numpy is not available` in Preview/Save Image | torch was built against numpy 1.x and a custom node upgraded numpy to 2.x: rebuild with numpy 2.0 headers (the script does), `uv pip install -p ~/ComfyUI/venv/bin/python --reinstall --no-deps <wheel>`. An incremental rebuild needs `build/CMakeCache.txt` removed first |
| `custom_op` AttributeError / `unsupported type list[int]` | torch too old (2.2.2 / 2.6): need 2.7.1 |

## Gotchas
- `--cpu` and `--lowvram` conflict; for a CPU run call `venv/bin/python main.py --cpu` directly (no fix needed).
- Don't `pip install -r requirements.txt` plainly in the ComfyUI venv after updates: it would pull the wrong torch. Use the filtered requirements (see install script) after `git pull`.
- `scripts/test-mps-fix-10-12.py` checks parts 10-12 against the CPU (run with `SKIP_BEFORE=1` for a clean after-only check: the before pass poisons grid_sample's cache). After updating ComfyUI, if images turn to noise again, re-run the small-matmul test: a new op may hit the same MPS bug (other transposed-view matmuls with <16 rows) and `mps_fix.py` may need to wrap it too.
- `scripts/test-sdpa.py` shows how far PyTorch's SDPA gets on MPS (correct, but limited to ~11k tokens by the 4 GB buffer).
- Verified working models: SD 1.5, Z-Image Turbo (~25 s/step), Hunyuan3D 2 (shape, ~133 s). TripoSplat sampling works (16 s/step); Render Splat works after parts 3, 8 and 9 (50 views at 1536 px in about 4 min). The splat-to-mesh nodes (Extract Mesh from Splat, Decimate, UV Unwrap, Bake Texture From Views) work but are faster on the CPU (2026-12-14).
- Untested: SDXL, large resolutions, video/newer model families, fp8/quantized models (likely CUDA-oriented and unsupported on MPS).
