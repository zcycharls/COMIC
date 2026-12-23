# -*- coding: utf-8 -*-
"""只读检查：两个 ComfyUI 端口和 Ollama 是否可用、有没有校对模型。不启动、不停止任何进程。"""
import argparse, json, os, sys, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CONFIG = os.path.join(ROOT, "config", "wai_v17_baseline.json")


def get(url, timeout=3):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return True, json.loads(r.read().decode("utf-8", "replace"))
    except Exception as e:
        return False, str(e)


def main(argv=None):
    ap = argparse.ArgumentParser(description="只读检查 ComfyUI 和 Ollama")
    ap.add_argument("--config", default=None, help="配置文件，默认 config/wai_v17_baseline.json")
    a = ap.parse_args(argv)
    cfg = json.load(open(a.config or DEFAULT_CONFIG, encoding="utf-8"))
    failed = False
    for port in cfg["ports"]:
        ok, d = get("http://%s:%d/system_stats" % (cfg["comfy_host"], port))
        if ok:
            devs = d.get("devices") or []
            print("UP  ", port, "; ".join("%s vram_free=%s/%s" % (x.get("name"), x.get("vram_free"), x.get("vram_total")) for x in devs))
        else:
            print("DOWN", port, d)
            failed = True
    ok, d = get(cfg["ollama_url"].rstrip("/") + "/api/tags")
    if ok:
        names = [m.get("name") for m in d.get("models", [])]
        has_qc = cfg["qc_model"] in names
        print("Ollama UP; models:", ", ".join(names) or "(none)", "| qc model %s: %s" % (cfg["qc_model"], "yes" if has_qc else "no"))
        if not has_qc:
            failed = True
    else:
        print("Ollama DOWN", d)
        failed = True
    ok, d = get(cfg["ollama_url"].rstrip("/") + "/api/ps")
    if ok:
        print("Ollama loaded:", ", ".join("%s(%s)" % (m.get("name"), m.get("size_vram")) for m in d.get("models", [])) or "(none)")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
