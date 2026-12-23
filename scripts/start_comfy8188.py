# -*- coding: utf-8 -*-
"""Start ComfyUI on port 8188 with CUDA_VISIBLE_DEVICES=0. Do not kill 8189."""
import os, time, urllib.request, subprocess

COMFY = "http://127.0.0.1:8188"
CWD = r"C:\\Users\\16627\\Desktop\\ComfyUI"
PYTHON = r"C:\\Users\\16627\\miniconda3\\envs\\comfyui\\python.exe"

def up(url, timeout=3):
    try:
        with urllib.request.urlopen(url + "/system_stats", timeout=timeout) as r:
            return r.status == 200, r.read().decode("utf-8", "replace")
    except Exception as e:
        return False, str(e)

def main():
    ok9, info9 = up("http://127.0.0.1:8189")
    print("8189 up?", ok9, (info9[:200] if ok9 else info9), flush=True)
    ok8, info8 = up(COMFY)
    print("8188 up?", ok8, (info8[:200] if ok8 else info8), flush=True)
    if ok8:
        print("8188 already running, not starting another", flush=True)
        print(info8[:2000], flush=True)
        return

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["TQDM_DISABLE"] = "1"
    env["CUDA_VISIBLE_DEVICES"] = "0"
    print("starting ComfyUI 8188 on GPU 0 in a new console", flush=True)
    subprocess.Popen(
        [PYTHON, "-u", "main.py", "--port", "8188", "--listen", "127.0.0.1"],
        cwd=CWD,
        env=env,
        creationflags=subprocess.CREATE_NEW_CONSOLE,
    )
    deadline = time.time() + 180
    while time.time() < deadline:
        ok8, info8 = up(COMFY, timeout=5)
        if ok8:
            print("ComfyUI 8188 is up", flush=True)
            print(info8[:2000], flush=True)
            return
        print("waiting for 8188...", flush=True)
        time.sleep(3)
    raise SystemExit("ComfyUI 8188 did not come up within 180s")

if __name__ == "__main__":
    main()
