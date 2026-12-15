#!/bin/zsh
# Launch AUTOMATIC1111 WebUI on the RX 6950 XT via MPS (Intel Mac / Hackintosh). torch 2.2.2 + Python 3.10 in ./venv.
# Flags: A1111's own macOS defaults (--upcast-sampling --no-half-vae --use-cpu interrogate). Extra args pass through.
# mps_linear_fix.py is loaded first: without it every image is noise (see that file).
cd ~/stable-diffusion-webui || exit 1
export PYTORCH_ENABLE_MPS_FALLBACK=1
exec venv/bin/python -u -c "
import sys, runpy
import mps_linear_fix
sys.argv = ['launch.py'] + sys.argv[1:]
runpy.run_path('launch.py', run_name='__main__')
" --skip-torch-cuda-test --upcast-sampling --no-half-vae --use-cpu interrogate "$@"
