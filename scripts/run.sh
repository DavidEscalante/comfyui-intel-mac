#!/bin/zsh
# Launch ComfyUI via MPS with the small-matmul workaround loaded first (see mps_fix.py).
# --lowvram because ComfyUI thinks all system RAM is VRAM on macOS, but a discrete AMD card has its own (e.g. 16 GB).
# Extra args pass through (note: --cpu conflicts with --lowvram; run main.py directly for CPU).
cd ~/ComfyUI && exec venv/bin/python -c "
import sys, runpy
import mps_fix
sys.argv = ['main.py'] + sys.argv[1:]
runpy.run_path('main.py', run_name='__main__')
" --lowvram --listen 127.0.0.1 --port 8188 "$@"
