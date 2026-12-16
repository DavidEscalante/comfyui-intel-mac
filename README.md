# comfyui-intel-mac

ComfyUI on an **Intel Mac / Hackintosh with an AMD GPU**, using Metal (MPS). Tested on an i9-10900KF + Radeon RX 6950 XT 16 GB, macOS 15.7, November 2026.

On this hardware ComfyUI does not install with a plain `pip install`. This repo holds what it took to make it work: the build scripts, the workarounds for three PyTorch/MPS problems, and the tests that proved each one.

SD 1.5 at 512x512, 20 steps: **about 10 s on the GPU** (167 s on CPU).

## Why it is not just `pip install`

1. **No official PyTorch for Intel Macs after 2.2.2**, and current ComfyUI needs 2.7 or newer. So PyTorch (and a matching torchvision) is built from source. No full Xcode is needed, only the Command Line Tools.
2. **PyTorch 2.7.1 MPS returns wrong results on AMD GPUs** for matmul / `F.linear` with fewer than 16 rows when the weight is a transposed view. Every image comes out as noise. The official 2.2.2 has the same bug for `F.linear`.
3. **`Invalid buffer size: 4.00 GB`** in big attention (about 32k tokens, seen with TripoSplat). ComfyUI reports all system RAM as free memory on macOS, so its chunked attention picks chunks larger than Metal's single-buffer limit.
4. **`MPS backend out of memory`** in a later node. PyTorch keeps freed GPU buffers cached and ComfyUI only clears the cache when models load or unload.
5. **More MPS bugs on this GPU** (2026-12-09 to 2026-12-14): strided conv2d fails, fp16 layer_norm returns NaN, int64 reductions crash the Metal compiler, sorting returns wrong results, the 3x3 matrix inverse leaks memory, and changing tensor shapes force a recompile each time.

`scripts/mps_fix.py` fixes 2 to 5 (parts 1-12 in its docstring) and is loaded by `scripts/run.sh` before ComfyUI starts. The details, measurements and error messages for each are in [SKILL.md](SKILL.md).

## Quick start

Requirements: Command Line Tools (`xcode-select --install`), `git`, [`uv`](https://docs.astral.sh/uv/), Python 3.11 available to uv, about 15 GB free disk.

```bash
git clone https://github.com/DavidEscalante/comfyui-intel-mac.git
cd comfyui-intel-mac

# 1. Build PyTorch 2.7.1 (20-60 min, run in the background)
nohup ./scripts/build-torch.sh > ~/pytorch-intel-build.log 2>&1 &
#    wait for the last log line BUILD_DONE

# 2. Build the matching torchvision 0.22.1
./scripts/build-torchvision.sh

# 3. Install ComfyUI into ~/ComfyUI (own venv, wheels, MPS fix, launcher)
./scripts/install-comfyui.sh

# 4. Put checkpoints in ~/ComfyUI/models/checkpoints, then run
~/ComfyUI/run.sh        # http://127.0.0.1:8188
```

On a second machine of the same kind (x86_64, macOS 15+, Python 3.11) skip steps 1 and 2: copy the two built `.whl` files (about 76 MB) and run `./scripts/install-comfyui.sh <folder-with-wheels>`. Keep the wheels somewhere safe, because they are what takes hours to rebuild. They are not stored in this repo.

Apple Silicon does not need any of this; the official PyTorch wheels work there.

## Open them like Mac apps

```bash
./mac-app/build.sh      # "ComfyUI.app" and "Stable Diffusion.app" into /Applications/Claude Apps
```

Needs the Swift compiler from Xcode or the Command Line Tools. Each app starts its server, shows the interface in its own window and stops the server when you quit. Build after installing the tool itself.

## Stable Diffusion WebUI (AUTOMATIC1111) too

The same machine also runs [AUTOMATIC1111's WebUI](https://github.com/AUTOMATIC1111/stable-diffusion-webui). It is simpler: the official PyTorch 2.2.2 wheels, no source build.

```bash
./automatic1111/install-webui.sh       # clones dev branch into ~/stable-diffusion-webui, Python 3.10 venv
~/stable-diffusion-webui/run.sh        # http://127.0.0.1:7860
```

It hits the same noise bug, so `run.sh` loads `automatic1111/mps_linear_fix.py` first. SD 1.5 at 512x512, 20 steps: about 7 s. It runs SD 1.x / 2.x / SDXL only; use ComfyUI for the newer models.

## Verify, do not just trust "it starts"

| Script | What it checks |
|---|---|
| `scripts/test-small-matmul.py` | Whether a torch build has the small-matmul bug. On the affected build the `view` and `F.linear` rows are about 0.4-0.7 for batch sizes below 16. |
| `scripts/test-attention-limit.py` | Reproduces the 4 GB buffer error with ComfyUI's own attention at 32k tokens. Run from `~/ComfyUI`, once without and once with `--with-fix`. |
| `scripts/test-sdpa.py` | Shows PyTorch's built-in attention is correct but limited to about 11k tokens on this GPU. |

Then generate one image and look at it. Noise means the fix was not loaded (start with `run.sh`, not `main.py`).

## Verified models

SD 1.5, Z-Image Turbo (about 25 s/step), Hunyuan3D 2 shape (about 133 s). TripoSplat sampling runs at about 16 s/step.

Untested: SDXL, large resolutions, video models, and int8 / fp8 quantized models (their kernels are mostly written for NVIDIA).

## Use as a Claude Code skill

`SKILL.md` is a Claude Code skill. To install it, clone this repo into the skills folder:

```bash
git clone https://github.com/DavidEscalante/comfyui-intel-mac.git ~/.claude/skills/comfyui-intel-mac
```

## Layout

```
SKILL.md                      full procedure, failure table, gotchas
scripts/build-torch.sh        PyTorch 2.7.1 from source (MPS on, no Xcode)
scripts/build-torchvision.sh  torchvision 0.22.1 against that build
scripts/install-comfyui.sh    ComfyUI + venv + wheels + fix + launcher
scripts/mps_fix.py            the workarounds, parts 1-12 (read the docstring)
scripts/run.sh                launcher that loads mps_fix.py first
scripts/test-mps-fix-10-12.py checks parts 10-12 against the CPU
scripts/test-*.py             reproduce and verify each problem
mac-app/                      the two Mac apps (Swift source, icons, build.sh)
automatic1111/                Stable Diffusion WebUI: installer, launcher, F.linear fix, tests
```

## Licence

MIT, see [LICENSE](LICENSE). ComfyUI, PyTorch and AUTOMATIC1111 keep their own licences; this repo only holds scripts and patches around them.
