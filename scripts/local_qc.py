# -*- coding: utf-8 -*-
"""本地视觉模型校对漫画画面结构（Ollama，默认 qwen3.6:35b）。

重要：本地模型只做初筛。2026-12-23 试用 9 张，与人工一致 7 张；漏判过「车灯与前叉脱开」和
「驾驶椅能否旋转看不清」。所以本地「通过」一律记为「初筛通过」，不是最终验收；
「不通过」「存疑」「无法判断」进入待重画 / 人工复核清单。

checks JSON 格式：
{
  "images_dir": "可选，相对 checks 文件所在目录；也可用 --images 指定",
  "items": [
    {"id": "P06_03", "file": "panels/P06_03.png", "checks": ["...", "..."],
     "job_id": "可选，对应 jobs 里的 id，默认等于 id", "human": "可选，人工结论，用于算一致率", "human_note": "可选"}
  ]
}
也接受直接是 items 列表。
只用 Python 标准库。
"""
import argparse, base64, csv, json, os, subprocess, sys, threading, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEFAULT_CONFIG = os.path.join(ROOT, "config", "wai_v17_baseline.json")
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import generate_wai as G  # noqa: E402
FENCE = chr(96) * 3
VERDICTS = ("通过", "不通过", "存疑")
SCREEN_PASS = "初筛通过"
NOTE_NOT_FINAL = "本地「通过」只是初筛通过，不是最终验收；最终是否采用仍需人工或用户确认。"


def load_config(path=None):
    with open(path or DEFAULT_CONFIG, encoding="utf-8") as f:
        return json.load(f)


def load_checks(path):
    with open(path, encoding="utf-8") as f:
        doc = json.load(f)
    if isinstance(doc, list):
        doc = {"items": doc}
    items = doc.get("items")
    if not isinstance(items, list) or not items:
        raise SystemExit("checks 文件里没有 items: %s" % path)
    for it in items:
        for k in ("id", "file", "checks"):
            if k not in it:
                raise SystemExit("检查项缺少字段 %s: %s" % (k, json.dumps(it, ensure_ascii=False)[:200]))
        if not isinstance(it["checks"], list) or not it["checks"]:
            raise SystemExit("检查项 %s 的 checks 必须是非空列表" % it["id"])
    base = os.path.dirname(os.path.abspath(path))
    images_dir = doc.get("images_dir")
    if images_dir and not os.path.isabs(images_dir):
        images_dir = os.path.join(base, images_dir)
    return doc, items, images_dir


def smi():
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu",
                                       "--format=csv,noheader,nounits"], text=True, timeout=20)
        return [l.strip() for l in out.strip().splitlines()]
    except Exception as e:
        return ["nvidia-smi unavailable: %s" % e]


def ollama_ps(exe):
    for cand in (exe, "ollama"):
        if not cand:
            continue
        try:
            return subprocess.check_output([cand, "ps"], text=True, encoding="utf-8", errors="replace", timeout=20).strip()
        except Exception:
            continue
    return "ollama ps unavailable"


def ollama_stop(model, exe, url=None):
    """卸载模型，不删除模型文件。先试 ollama stop；找不到命令时改用 API：keep_alive=0 让 Ollama 立即卸载。"""
    for cand in (exe, "ollama"):
        if not cand:
            continue
        try:
            r = subprocess.run([cand, "stop", model], check=False, timeout=60,
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            if r.returncode == 0:
                return "cli"
        except Exception:
            continue
    if url:
        try:
            body = json.dumps({"model": model, "keep_alive": 0}).encode("utf-8")
            req = urllib.request.Request(url.rstrip("/") + "/api/generate", data=body, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=60) as r:
                r.read()
            return "api"
        except Exception:
            return None
    return None


class Sampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.halt = threading.Event()
        self.peak = {}

    def run(self):
        while not self.halt.is_set():
            for l in smi():
                p = [x.strip() for x in l.split(",")]
                if len(p) >= 2 and p[0].isdigit():
                    try:
                        self.peak[p[0]] = max(self.peak.get(p[0], 0), int(float(p[1])))
                    except ValueError:
                        pass
            self.halt.wait(0.5)


def build_prompt(it):
    checks = "\n".join("- " + c for c in it["checks"])
    return (
        "你是漫画画面结构校对员。请仔细看这张图，只按下面的检查项判断画面结构、透视、动作和道具是否符合要求。"
        "不要评价画风、上色、线条或美观。不要根据常识补全图里看不到的结构；看不清就说看不清。\n\n检查项：\n" + checks +
        "\n\n判定规则：任一检查项明确不符合 -> 不通过；关键部位被遮挡或看不清 -> 存疑；所有检查项都符合 -> 通过。\n\n"
        "只输出一个 JSON 对象，不要输出其他文字、不要用代码块。格式：\n"
        '{"结论": "通过 或 不通过 或 存疑", "看到了什么": "客观描述图中与检查项有关的内容", "理由": "逐条对照检查项说明为什么这样判"}'
    )


def parse_json(text):
    t = (text or "").strip()
    if t.startswith(FENCE):
        t = t.strip(chr(96))
        if t.lower().startswith("json"):
            t = t[4:]
    s, e = t.find("{"), t.rfind("}")
    if s >= 0 and e > s:
        try:
            return json.loads(t[s:e + 1])
        except Exception:
            return None
    return None


def normalize(v):
    if not isinstance(v, str):
        return None
    v = v.strip()
    if v in VERDICTS:
        return v
    for k in ("不通过", "存疑", "通过"):
        if k in v:
            return k
    return None


def screen_label(local):
    if local == "通过":
        return SCREEN_PASS
    if local == "不通过":
        return "不通过"
    if local == "存疑":
        return "存疑"
    return "无法判断"


def ask(url, model, prompt, image_b64, timeout=1200):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt, "images": [image_b64]}],
        "stream": False, "think": False, "format": "json", "keep_alive": "10m",
        "options": {"temperature": 0, "num_ctx": 8192, "num_predict": 800},
    }
    req = urllib.request.Request(url.rstrip("/") + "/api/chat", data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def md_escape(s):
    return (s or "").replace("|", "\\|").replace("\n", " ")


def write_reports(out_dir, tag, log, results):
    os.makedirs(out_dir, exist_ok=True)
    jp = os.path.join(out_dir, "qc_%s.json" % tag)
    cp = os.path.join(out_dir, "qc_%s.csv" % tag)
    mp = os.path.join(out_dir, "qc_%s.md" % tag)
    with open(jp, "w", encoding="utf-8") as f:
        json.dump(log, f, ensure_ascii=False, indent=2)
    with open(cp, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "文件", "本地结论", "初筛结果", "处理", "耗时s", "看到了什么", "理由", "人工结论", "与人工一致"])
        for r in results:
            p = r.get("parsed") or {}
            w.writerow([r["id"], r["file"], r["local"] or "", r["screen"], r["action"], r["wall_s"],
                        p.get("看到了什么", ""), p.get("理由", "") if p else r.get("raw", ""),
                        r.get("human") or "", "" if r.get("agree") is None else ("是" if r["agree"] else "否")])
    n = len(results)
    cnt = {}
    for r in results:
        cnt[r["screen"]] = cnt.get(r["screen"], 0) + 1
    lines = ["# 本地校对报告（%s）" % log["model"], "",
             "> " + NOTE_NOT_FINAL, "",
             "- 图片数：%d" % n,
             "- 初筛通过：%d；不通过：%d；存疑：%d；无法判断：%d" % (
                 cnt.get(SCREEN_PASS, 0), cnt.get("不通过", 0), cnt.get("存疑", 0), cnt.get("无法判断", 0)),
             "- 总耗时：%.1f 秒" % log.get("total_wall_s", 0),
             "- 峰值显存 MiB：%s" % json.dumps(log.get("peak_vram_mib", {}), ensure_ascii=False),
             "- 模型占用：%s" % (log.get("ollama_ps_last") or "").replace("\n", " / ")]
    judged = [r for r in results if r.get("agree") is not None]
    if judged:
        lines.append("- 与人工结论一致：%d/%d" % (sum(1 for r in judged if r["agree"]), len(judged)))
    lines += ["", "| # | id | 本地结论 | 初筛结果 | 处理 | 耗时s | 看到了什么 | 理由 |",
              "|---|---|---|---|---|---|---|---|"]
    for i, r in enumerate(results, 1):
        p = r.get("parsed") or {}
        reason = p.get("理由", "") if p else ("JSON 解析失败，原始输出：" + (r.get("raw") or "") + (" 错误：" + r["error"] if r.get("error") else ""))
        lines.append("| %d | %s | %s | %s | %s | %s | %s | %s |" % (
            i, md_escape(r["id"]), r["local"] or "-", r["screen"], r["action"], r["wall_s"],
            md_escape(p.get("看到了什么", "")), md_escape(reason)))
    todo = [r for r in results if r["screen"] != SCREEN_PASS]
    lines += ["", "## 待重画 / 人工复核", ""]
    if not todo:
        lines.append("无。但初筛通过的图仍需人工确认后才算最终验收。")
    for r in todo:
        p = r.get("parsed") or {}
        lines.append("- %s（%s）：%s。%s" % (r["id"], r["file"], r["screen"], md_escape(p.get("理由", "") or r.get("error") or "")))
    lines += ["", "## 初筛通过（仍需人工确认）", ""]
    passed = [r["id"] for r in results if r["screen"] == SCREEN_PASS]
    lines.append("、".join(passed) if passed else "无")
    with open(mp, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return jp, cp, mp


def run_qc(checks_path, images_dir=None, out_dir=None, model=None, config=None, dry_run=False,
           stop_model=True, only=None, tag=None):
    cfg = load_config(config)
    model = model or cfg["qc_model"]
    tag = tag or model.replace(":", "_").replace("/", "_")
    doc, items, doc_dir = load_checks(checks_path)
    img_root = images_dir or doc_dir or os.path.dirname(os.path.abspath(checks_path))
    out_dir = out_dir or os.path.join(ROOT, "runs", "qc")
    if only:
        items = [it for it in items if it["id"] in only or it.get("job_id", it["id"]) in only]

    if dry_run:
        print("[dry-run] 校对：不连接 Ollama，不加载模型，不写报告")
        print("[dry-run] 模型 %s | 接口 %s/api/chat | 图片目录 %s | 报告目录 %s | 检查 %d 项" % (
            model, cfg["ollama_url"], img_root, out_dir, len(items)))
        missing = 0
        for it in items:
            p = os.path.join(img_root, it["file"])
            ok = os.path.exists(p)
            missing += 0 if ok else 1
            print("  - %s -> %s [%s] 检查 %d 条" % (it["id"], it["file"], "有图" if ok else "缺图", len(it["checks"])))
        print("[dry-run] 缺图 %d 张。%s" % (missing, NOTE_NOT_FINAL))
        return {"results": [], "missing": missing, "reports": None}

    os.makedirs(out_dir, exist_ok=True)
    logf = open(os.path.join(out_dir, "qc_%s.log" % tag), "a", encoding="utf-8")

    def log(*a):
        s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in a)
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    results = []
    meta = {"model": model, "checks": os.path.abspath(checks_path), "images_dir": os.path.abspath(img_root),
            "vram_before": smi(), "ollama_ps_before": ollama_ps(cfg.get("ollama_exe")),
            "note": NOTE_NOT_FINAL}
    log("before:", meta["vram_before"])
    peak = {}
    t_all = time.time()
    try:
        if any(os.path.exists(os.path.join(img_root, it["file"])) for it in items):
            host = cfg.get("comfy_host", "127.0.0.1")
            ports = cfg.get("ports") or [8188, 8189]
            freed = G.unload_models(host, ports)
            meta["comfy_unloaded"] = freed
            log("comfy unload:", freed or "no live ComfyUI")
            meta["vram_after_comfy_unload"] = smi()
            log("after comfy unload:", meta["vram_after_comfy_unload"])
        for i, it in enumerate(items):
            path = os.path.join(img_root, it["file"])
            rec = {"id": it["id"], "file": it["file"], "job_id": it.get("job_id", it["id"]), "order": i + 1,
                   "human": it.get("human"), "human_note": it.get("human_note")}
            content, parsed, err, resp, wall = "", None, None, {}, 0.0
            if not os.path.exists(path):
                err = "missing image: " + path
            else:
                with open(path, "rb") as f:
                    img = base64.b64encode(f.read()).decode()
                smp = Sampler()
                smp.start()
                t0 = time.time()
                try:
                    resp = ask(cfg["ollama_url"], model, build_prompt(it), img)
                except Exception as e:
                    err = repr(e)
                    if hasattr(e, "read"):
                        try:
                            err += " " + e.read().decode("utf-8", "replace")
                        except Exception:
                            pass
                wall = time.time() - t0
                smp.halt.set()
                smp.join(timeout=2)
                for k, v in smp.peak.items():
                    peak[k] = max(peak.get(k, 0), v)
                content = (resp.get("message") or {}).get("content", "")
                parsed = parse_json(content) if content else None
            local = normalize((parsed or {}).get("结论")) if parsed else None
            rec.update({
                "wall_s": round(wall, 2),
                "load_s": round(resp.get("load_duration", 0) / 1e9, 2),
                "prompt_eval_s": round(resp.get("prompt_eval_duration", 0) / 1e9, 2),
                "eval_s": round(resp.get("eval_duration", 0) / 1e9, 2),
                "raw": content, "parsed": parsed, "error": err,
                "local": local,
            })
            rec["screen"] = screen_label(local)
            rec["action"] = {SCREEN_PASS: "人工确认后才算验收", "不通过": "待重画", "存疑": "人工复核", "无法判断": "人工复核"}[rec["screen"]]
            rec["agree"] = (local == it["human"]) if (local and it.get("human")) else None
            results.append(rec)
            log(json.dumps({k: rec[k] for k in ("id", "local", "screen", "wall_s", "load_s", "error")}, ensure_ascii=False))
    finally:
        meta["total_wall_s"] = round(time.time() - t_all, 2)
        meta["peak_vram_mib"] = peak
        meta["ollama_ps_last"] = ollama_ps(cfg.get("ollama_exe"))
        if stop_model:
            ok = ollama_stop(model, cfg.get("ollama_exe"), cfg.get("ollama_url"))
            meta["ollama_stopped"] = ok
            log("ollama stop", model, ("ok via " + ok) if ok else "failed")
        meta["vram_after"] = smi()
        meta["results"] = results
        paths = write_reports(out_dir, tag, meta, results)
        log("reports:", *paths)
        logf.close()
    meta["reports"] = paths
    return meta


def main(argv=None):
    ap = argparse.ArgumentParser(description="本地视觉模型校对（初筛，不是最终验收）")
    ap.add_argument("--checks", required=True)
    ap.add_argument("--images", default=None, help="图片根目录，checks 里的 file 相对它")
    ap.add_argument("--out", default=None, help="报告目录")
    ap.add_argument("--model", default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--only", default="")
    ap.add_argument("--keep-model", action="store_true", help="校对后不执行 ollama stop")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    only = set(x.strip() for x in a.only.split(",") if x.strip()) or None
    meta = run_qc(a.checks, a.images, a.out, a.model, a.config, a.dry_run, not a.keep_model, only)
    if a.dry_run:
        return 0
    if any(r.get("error") for r in meta.get("results") or []):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
