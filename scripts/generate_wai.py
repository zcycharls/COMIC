# -*- coding: utf-8 -*-
"""WAI-Illustrious-SDXL v17 纯文生图批量出图（双 ComfyUI 端口并行）。

基准：waiIllustriousSDXL_v170.safetensors，EmptyLatentImage，denoise 1.0，28 steps，CFG 6，
euler_ancestral / normal，CLIP skip -2。只做纯文生图，没有图生图入口；重画只换提示词或种子。
只用 Python 标准库。

jobs JSON 格式（与《三界之门》wai_jobs.json 相同）：
{
  "style": "...",            # 可选，默认取 config/wai_v17_baseline.json
  "neg": "...",              # 可选
  "neg_sheet": "...",        # 可选，sheet=true 的任务用
  "jobs": [
    {"id": "P06_03", "dir": "panels", "w": 1216, "h": 832, "prompt": "...", "seed": 2202056,
     "sheet": false, "out_name": "P06_03.png", "neg_extra": "可选", "style_override": "可选"}
  ]
}
"""
import argparse, json, os, sys, time, threading, urllib.request, urllib.parse, urllib.error, queue

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CONFIG = os.path.join(ROOT, "config", "wai_v17_baseline.json")

# 出图基准锁定值。jobs 里若试图改这些，直接报错，避免悄悄偏离基准。
LOCKED = {"steps": 28, "cfg": 6.0, "sampler_name": "euler_ancestral", "scheduler": "normal",
          "denoise": 1.0, "clip_skip": -2}
FORBIDDEN_JOB_KEYS = {"image", "init_image", "input_image", "ref_image", "reference", "denoise",
                      "img2img", "steps", "cfg", "sampler_name", "scheduler"}


def load_config(path=None):
    with open(path or DEFAULT_CONFIG, encoding="utf-8") as f:
        return json.load(f)


def http(method, url, data=None, timeout=60):
    req = urllib.request.Request(url, method=method)
    body = None
    if data is not None:
        body = json.dumps(data).encode("utf-8")
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, body, timeout=timeout) as r:
        return r.read()


def port_up(host, port, timeout=3):
    try:
        http("GET", "http://%s:%d/system_stats" % (host, port), timeout=timeout)
        return True
    except Exception:
        return False


def unload_models(host, ports, min_free_ratio=0.7, timeout=30):
    """Ask live ComfyUI processes to drop loaded models. Does not stop the processes."""
    live = [p for p in ports if port_up(host, p)]
    if not live:
        return []
    for p in live:
        http("POST", "http://%s:%d/free" % (host, p), {"unload_models": True, "free_memory": True}, timeout=30)
    deadline = time.time() + timeout
    last = []
    while time.time() < deadline:
        last = []
        ready = True
        for p in live:
            stats = json.loads(http("GET", "http://%s:%d/system_stats" % (host, p), timeout=10))
            devices = stats.get("devices") or []
            if not devices:
                ready = False
            for d in devices:
                total = float(d.get("vram_total") or 0)
                free = float(d.get("vram_free") or 0)
                last.append({"port": p, "vram_free": free, "vram_total": total})
                if total <= 0 or free < min_free_ratio * total:
                    ready = False
        if ready:
            return live
        time.sleep(0.5)
    raise SystemExit("ComfyUI still holds VRAM after /free; refusing to load the QC model: %s" % last)


def load_jobs(path, cfg):
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    if isinstance(doc, list):
        doc = {"jobs": doc}
    jobs = doc.get("jobs")
    if not isinstance(jobs, list) or not jobs:
        raise SystemExit("jobs 文件里没有 jobs 列表: %s" % path)
    merged = {
        "style": doc.get("style", cfg["style"]),
        "neg": doc.get("neg", cfg["neg"]),
        "neg_sheet": doc.get("neg_sheet", cfg["neg_sheet"]),
        "jobs": jobs,
    }
    seen = set()
    for j in jobs:
        for k in ("id", "w", "h", "prompt", "seed"):
            if k not in j:
                raise SystemExit("任务缺少字段 %s: %s" % (k, json.dumps(j, ensure_ascii=False)[:200]))
        bad = FORBIDDEN_JOB_KEYS & set(j)
        if bad:
            raise SystemExit("任务 %s 含有不允许的字段 %s：本流程只做纯文生图，参数锁定为基准值" % (j["id"], sorted(bad)))
        key = out_rel(j)
        if key in seen:
            raise SystemExit("输出文件重复: %s" % key)
        seen.add(key)
    return merged


def out_rel(job):
    name = job.get("out_name") or (job["id"] + ".png")
    return os.path.join(job.get("dir", ""), name)


def positive_text(doc, job):
    return (job.get("style_override") or doc["style"]) + job["prompt"]


def negative_text(doc, job):
    neg = doc["neg_sheet"] if job.get("sheet") else doc["neg"]
    if job.get("neg_extra"):
        neg = neg + ", " + job["neg_extra"]
    return neg


def workflow(doc, job, cfg, prefix, seed=None):
    return {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": cfg["ckpt"]}},
        "8": {"class_type": "CLIPSetLastLayer", "inputs": {"clip": ["1", 1], "stop_at_clip_layer": LOCKED["clip_skip"]}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": positive_text(doc, job), "clip": ["8", 0]}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": negative_text(doc, job), "clip": ["8", 0]}},
        "4": {"class_type": "EmptyLatentImage", "inputs": {"width": int(job["w"]), "height": int(job["h"]), "batch_size": 1}},
        "5": {"class_type": "KSampler", "inputs": {
            "seed": int(job["seed"] if seed is None else seed), "steps": LOCKED["steps"], "cfg": LOCKED["cfg"],
            "sampler_name": LOCKED["sampler_name"], "scheduler": LOCKED["scheduler"], "denoise": LOCKED["denoise"],
            "model": ["1", 0], "positive": ["2", 0], "negative": ["3", 0], "latent_image": ["4", 0]}},
        "6": {"class_type": "VAEDecode", "inputs": {"samples": ["5", 0], "vae": ["1", 2]}},
        "7": {"class_type": "SaveImage", "inputs": {"filename_prefix": prefix, "images": ["6", 0]}},
    }


class Logger:
    def __init__(self, path=None):
        self.path = path
        self.lock = threading.Lock()

    def __call__(self, *a):
        s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
        with self.lock:
            print(s, flush=True)
            if self.path:
                with open(self.path, "a", encoding="utf-8") as f:
                    f.write(s + "\n")


def run_one(host, port, doc, job, cfg, out_dir, prefix_root, log, timeout=900):
    dest = os.path.join(out_dir, out_rel(job))
    os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
    prefix = prefix_root + "/" + out_rel(job).replace("\\", "_").replace("/", "_").rsplit(".", 1)[0]
    api = workflow(doc, job, cfg, prefix)
    t0 = time.time()
    pid = json.loads(http("POST", "http://%s:%d/prompt" % (host, port), {"prompt": api, "client_id": "manga_local_workflow"}))["prompt_id"]
    while True:
        time.sleep(2)
        h = json.loads(http("GET", "http://%s:%d/history/%s" % (host, port, pid)))
        if pid in h:
            e = h[pid]
            st = e.get("status", {})
            if st.get("status_str") == "error":
                raise RuntimeError(json.dumps(st, ensure_ascii=False)[:1500])
            imgs = []
            for o in e.get("outputs", {}).values():
                imgs += o.get("images", [])
            if imgs:
                im = imgs[0]
                q = urllib.parse.urlencode({"filename": im["filename"], "subfolder": im.get("subfolder", ""), "type": im.get("type", "output")})
                data = http("GET", "http://%s:%d/view?%s" % (host, port, q), timeout=120)
                tmp = dest + ".part"
                with open(tmp, "wb") as f:
                    f.write(data)
                os.replace(tmp, dest)
                log("OK", port, job["id"], out_rel(job), "seed", job["seed"], "%.1fs" % (time.time() - t0))
                return {"id": job["id"], "file": out_rel(job), "seed": job["seed"], "port": port, "status": "ok", "seconds": round(time.time() - t0, 1)}
            if st.get("completed"):
                raise RuntimeError("completed but no image")
        if time.time() - t0 > timeout:
            raise RuntimeError("timeout")


def generate(jobs_path, out_dir, ports=(8188, 8189), host="127.0.0.1", only=None, overwrite=False,
             config=None, dry_run=False, log=None, prefix_root="manga_local_workflow"):
    """返回 dict：planned / skipped / done / failed。dry_run 时不连 ComfyUI，不写任何文件。"""
    cfg = load_config(config)
    doc = load_jobs(jobs_path, cfg)
    log = log or Logger(None)
    todo, skipped = [], []
    for j in doc["jobs"]:
        if only and j["id"] not in only and (j.get("out_name") or "") not in only:
            continue
        dest = os.path.join(out_dir, out_rel(j))
        if os.path.exists(dest) and not overwrite and not j.get("force"):
            skipped.append(j)
        else:
            todo.append(j)

    if dry_run:
        print("[dry-run] 出图：不连接 ComfyUI，不提交任何任务，不写文件")
        print("[dry-run] 模型 %s | steps %d | CFG %s | %s / %s | denoise %s | CLIP skip %d | EmptyLatentImage" % (
            cfg["ckpt"], LOCKED["steps"], LOCKED["cfg"], LOCKED["sampler_name"], LOCKED["scheduler"], LOCKED["denoise"], LOCKED["clip_skip"]))
        print("[dry-run] 端口 %s | 输出目录 %s | 待出 %d | 已存在跳过 %d" % (list(ports), out_dir, len(todo), len(skipped)))
        for i, j in enumerate(todo):
            port = ports[i % len(ports)]
            print("  - [%s] %s -> %s  %dx%d seed=%s sheet=%s" % (port, j["id"], out_rel(j), j["w"], j["h"], j["seed"], bool(j.get("sheet"))))
        for j in skipped:
            print("  - [跳过] %s -> %s（已存在）" % (j["id"], out_rel(j)))
        if todo:
            print("[dry-run] 第一个任务的正向提示词：")
            print("  " + positive_text(doc, todo[0]))
            print("[dry-run] 第一个任务的负面提示词：")
            print("  " + negative_text(doc, todo[0]))
        return {"planned": [j["id"] for j in todo], "skipped": [j["id"] for j in skipped], "done": [], "failed": []}

    os.makedirs(out_dir, exist_ok=True)
    log = Logger(os.path.join(out_dir, "generate.log"))
    live = [p for p in ports if port_up(host, p)]
    if todo and not live:
        raise SystemExit("ComfyUI 端口都不可用: %s。先启动 8188 / 8189。" % list(ports))
    if len(live) < len(ports):
        log("WARN 只有这些端口可用:", live)
    q = queue.Queue()
    for j in todo:
        q.put(j)
    done, failed = [], []
    lock = threading.Lock()

    def worker(port):
        while True:
            try:
                job = q.get_nowait()
            except queue.Empty:
                return
            last = None
            for attempt in range(2):
                try:
                    r = run_one(host, port, doc, job, cfg, out_dir, prefix_root, log)
                    with lock:
                        done.append(r)
                    last = None
                    break
                except Exception as ex:
                    last = repr(ex)[:800]
                    log("ERR", port, job["id"], last)
                    time.sleep(5)
            if last:
                with lock:
                    failed.append({"id": job["id"], "file": out_rel(job), "error": last})
            q.task_done()

    log("start jobs:", q.qsize(), "ports:", live, "skipped:", len(skipped))
    ts = [threading.Thread(target=worker, args=(p,)) for p in live]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    log("done ok=%d failed=%d skipped=%d" % (len(done), len(failed), len(skipped)))
    summary = {"planned": [j["id"] for j in todo], "skipped": [j["id"] for j in skipped], "done": done, "failed": failed}
    with open(os.path.join(out_dir, "generate_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description="WAI v17 纯文生图批量出图（双端口）")
    ap.add_argument("--jobs", required=True, help="jobs JSON")
    ap.add_argument("--out", required=True, help="输出根目录，图片写到 <out>/<dir>/<out_name 或 id.png>")
    ap.add_argument("--ports", default="8188,8189")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--only", default="", help="只出这些 id 或 out_name，逗号分隔")
    ap.add_argument("--overwrite", action="store_true", help="已存在的输出也重新生成（默认跳过）")
    ap.add_argument("--config", default=None)
    ap.add_argument("--dry-run", action="store_true", help="只打印计划，不连 ComfyUI，不写文件")
    a = ap.parse_args(argv)
    ports = [int(p) for p in a.ports.split(",") if p.strip()]
    only = set(x.strip() for x in a.only.split(",") if x.strip()) or None
    r = generate(a.jobs, a.out, ports, a.host, only, a.overwrite, a.config, a.dry_run)
    return 1 if r["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
