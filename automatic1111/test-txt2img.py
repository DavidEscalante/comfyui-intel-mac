"""Generate one image through a running WebUI started with --api, and save it. Usage: python3 test-txt2img.py [out.png]"""
import base64, json, sys, time, urllib.request

out = sys.argv[1] if len(sys.argv) > 1 else "test.png"
payload = {"prompt": "a lighthouse on a cliff at sunset, detailed, photo", "negative_prompt": "blurry, lowres",
           "steps": 20, "width": 512, "height": 512, "cfg_scale": 7, "seed": 42, "sampler_name": "Euler",
           "override_settings": {"sd_model_checkpoint": "sd-v1-5.safetensors"}}
for run in (1, 2):
    t = time.time()
    req = urllib.request.Request("http://127.0.0.1:7860/sdapi/v1/txt2img", json.dumps(payload).encode(),
                                 {"Content-Type": "application/json"})
    res = json.load(urllib.request.urlopen(req, timeout=900))
    print(f"run {run}: {time.time() - t:.1f} s")
open(out, "wb").write(base64.b64decode(res["images"][0]))
print("saved", out)
