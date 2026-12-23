# -*- coding: utf-8 -*-
"""总控：检查服务 -> WAI v17 纯文生图 -> 本地模型校对 -> 待重画清单 ->（可选）换种子重画再校对。

顺序固定：先出图，再校对。qwen3.6:35b 约 22GB，会拆到两张卡，不能和出图同时占显存。
默认不自动重画（--max-redraw-rounds 0）。重画仍是同一套纯文生图，只换种子，写到新目录，不覆盖上一轮。
本地「通过」只是初筛通过，不是最终验收。
只用 Python 标准库。
"""
import argparse, json, os, shutil, sys, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import generate_wai as G  # noqa: E402
import local_qc as Q  # noqa: E402

SEED_STEP = 1000


def ollama_up(url, timeout=3):
    try:
        with urllib.request.urlopen(url.rstrip("/") + "/api/tags", timeout=timeout) as r:
            return True, json.loads(r.read().decode("utf-8"))
    except Exception as e:
        return False, str(e)


def check_services(cfg, ports, host, need_ollama=True):
    info = {"comfy": {}, "ollama": None}
    for p in ports:
        info["comfy"][p] = G.port_up(host, p)
    ok, tags = ollama_up(cfg["ollama_url"])
    names = [m.get("name") for m in tags.get("models", [])] if ok else []
    info["ollama"] = {"up": ok, "models": names, "has_qc_model": cfg["qc_model"] in names}
    print("ComfyUI:", ", ".join("%s %s" % (p, "UP" if v else "DOWN") for p, v in info["comfy"].items()))
    print("Ollama:", "UP" if ok else "DOWN", "| %s: %s" % (cfg["qc_model"], "有" if info["ollama"]["has_qc_model"] else "没有"))
    return info


def job_index(doc):
    return {j["id"]: j for j in doc["jobs"]}


def selected_job_ids(jobs_doc, only):
    if not only:
        return None
    ids = set()
    for j in jobs_doc["jobs"]:
        if j["id"] in only or (j.get("out_name") or "") in only:
            ids.add(j["id"])
    return ids


def build_lists(results, jobs_by_id):
    redraw, review, screen_pass = [], [], []
    for r in results:
        jid = r.get("job_id") or r["id"]
        row = {"id": r["id"], "job_id": jid, "file": r["file"], "screen": r["screen"],
               "reason": ((r.get("parsed") or {}).get("理由") or r.get("error") or "")}
        if r["screen"] == Q.SCREEN_PASS:
            screen_pass.append(row)
        elif r["screen"] == "不通过":
            row["can_redraw"] = jid in jobs_by_id
            redraw.append(row)
        else:
            review.append(row)
    return redraw, review, screen_pass


def write_round_report(path, rnd, redraw, review, screen_pass, note=""):
    lines = ["# 第 %d 轮：待重画 / 人工复核清单" % rnd, "", "> " + Q.NOTE_NOT_FINAL, ""]
    if note:
        lines += [note, ""]
    lines += ["## 不通过：待重画（%d）" % len(redraw), ""]
    lines += ["- %s（%s）：%s" % (x["id"], x["file"], x["reason"].replace("\n", " ")) for x in redraw] or ["无"]
    lines += ["", "## 存疑 / 无法判断：人工复核（%d）" % len(review), ""]
    lines += ["- %s（%s）：%s。%s" % (x["id"], x["file"], x["screen"], x["reason"].replace("\n", " ")) for x in review] or ["无"]
    lines += ["", "## 初筛通过：仍需人工确认（%d）" % len(screen_pass), ""]
    lines.append("、".join(x["id"] for x in screen_pass) or "无")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def make_redraw_jobs(src_doc, redraw, prev_dir, round_dir, rnd, seed_offset):
    jobs_by_id = job_index(src_doc)
    new_jobs, checks_items, missing = [], [], []
    for x in redraw:
        j = jobs_by_id.get(x["job_id"])
        if not j:
            missing.append(x["id"])
            continue
        nj = dict(j)
        nj.pop("force", None)
        # 种子始终以第 0 轮的原始种子为基准：第 rnd 轮 = 原始种子 + seed_offset * rnd
        base_seed = int(j.get("_base_seed", j["seed"]))
        nj["_base_seed"] = base_seed
        nj["seed"] = base_seed + seed_offset * rnd
        base_name = j.get("_base_name") or (j.get("out_name") or (j["id"] + ".png"))
        nj["_base_name"] = base_name
        ext = os.path.splitext(base_name)[1] or ".png"
        base = os.path.splitext(os.path.basename(base_name))[0]
        nj["dir"] = "images"
        nj["out_name"] = "%s__r%d_s%d%s" % (base, rnd, nj["seed"], ext)
        new_jobs.append(nj)
    doc = {"style": src_doc["style"], "neg": src_doc["neg"], "neg_sheet": src_doc["neg_sheet"], "jobs": new_jobs}
    return doc, missing


def main(argv=None):
    ap = argparse.ArgumentParser(description="出图 + 本地校对总控")
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--checks", required=True)
    ap.add_argument("--out", required=True, help="本次运行目录，例如 runs/sanjie_sample")
    ap.add_argument("--ports", default="8188,8189")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--only", default="", help="只处理这些 jobs id，逗号分隔")
    ap.add_argument("--max-redraw-rounds", type=int, default=0, help="自动换种子重画的最大轮数，默认 0（不自动重画）")
    ap.add_argument("--seed-offset", type=int, default=SEED_STEP)
    ap.add_argument("--skip-generate", action="store_true", help="不出图，只校对 --out 下已有图片")
    ap.add_argument("--skip-qc", action="store_true", help="只出图，不校对")
    ap.add_argument("--keep-model", action="store_true")
    ap.add_argument("--config", default=None)
    ap.add_argument("--dry-run", action="store_true", help="只检查和打印计划；不提交出图，不加载模型，不写文件")
    a = ap.parse_args(argv)

    if a.max_redraw_rounds < 0 or a.max_redraw_rounds > 5:
        raise SystemExit("--max-redraw-rounds 取值 0 到 5")
    cfg = G.load_config(a.config)
    ports = [int(p) for p in a.ports.split(",") if p.strip()]
    only = set(x.strip() for x in a.only.split(",") if x.strip()) or None
    jobs_doc = G.load_jobs(a.jobs, cfg)
    _, check_items, _ = Q.load_checks(a.checks)
    jobs_by_id = job_index(jobs_doc)
    only_ids = selected_job_ids(jobs_doc, only)
    if only_ids is not None:
        check_items = [it for it in check_items if it["id"] in only_ids or it.get("job_id", it["id"]) in only_ids]
    unlinked = [it["id"] for it in check_items if it.get("job_id", it["id"]) not in jobs_by_id]

    print("== 服务检查（只读）==")
    svc = check_services(cfg, ports, a.host)
    if unlinked:
        print("提示：这些检查项在 jobs 里找不到对应任务，不通过时只能人工处理，不能自动重画:", unlinked)

    r0 = os.path.join(a.out, "round0")
    if a.dry_run:
        print("\n== 第 0 轮出图 ==")
        if a.skip_generate:
            print("[dry-run] --skip-generate：跳过出图")
        else:
            G.generate(a.jobs, r0, ports, a.host, only, False, a.config, True)
        print("\n== 第 0 轮校对 ==")
        if a.skip_qc:
            print("[dry-run] --skip-qc：跳过校对")
        else:
            Q.run_qc(a.checks, r0, os.path.join(r0, "qc"), None, a.config, True, True, only_ids)
        print("\n== 重画 ==")
        print("[dry-run] 自动重画最大轮数 %d（0 表示不自动重画）。重画只换种子（每轮 +%d），纯文生图，写入 roundN 新目录。" % (
            a.max_redraw_rounds, a.seed_offset))
        print("[dry-run] 顺序：出图全部结束 -> ComfyUI /free 卸载模型 -> 本地校对 -> ollama stop。不会同时占用显存。")
        print("[dry-run] " + Q.NOTE_NOT_FINAL)
        return 0

    if not a.skip_generate and not any(svc["comfy"].values()):
        raise SystemExit("两个 ComfyUI 端口都不可用，停止。")
    if not a.skip_qc and not svc["ollama"]["has_qc_model"]:
        raise SystemExit("Ollama 不可用或没有 %s，停止。" % cfg["qc_model"])

    os.makedirs(a.out, exist_ok=True)
    summary = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "rounds": [], "note": Q.NOTE_NOT_FINAL}

    # 第 0 轮
    qc_failed = False
    if not a.skip_generate:
        gen = G.generate(a.jobs, r0, ports, a.host, only, False, a.config, False)
        if gen.get("failed"):
            raise SystemExit("出图失败: %s" % [x["id"] for x in gen["failed"]])
    cur_checks = a.checks
    cur_dir = r0
    cur_jobs_doc = jobs_doc
    final_state = {}

    for rnd in range(0, a.max_redraw_rounds + 1):
        if a.skip_qc:
            break
        qc_out = os.path.join(cur_dir, "qc")
        last_round = rnd == a.max_redraw_rounds
        meta = Q.run_qc(cur_checks, cur_dir, qc_out, None, a.config, False, (not a.keep_model),
                        only_ids if rnd == 0 else None)
        results = meta["results"]
        if any(r.get("error") for r in results):
            qc_failed = True
        redraw, review, screen_pass = build_lists(results, job_index(cur_jobs_doc))
        rp = os.path.join(cur_dir, "round%d_todo.md" % rnd)
        write_round_report(rp, rnd, redraw, review, screen_pass)
        summary["rounds"].append({"round": rnd, "dir": cur_dir, "report": meta["reports"][2], "todo": rp,
                                  "redraw": [x["id"] for x in redraw], "review": [x["id"] for x in review],
                                  "screen_pass": [x["id"] for x in screen_pass]})
        for r in results:
            final_state[r["id"]] = r["screen"]
        print("第 %d 轮：不通过 %d，存疑/无法判断 %d，初筛通过 %d。清单 %s" % (rnd, len(redraw), len(review), len(screen_pass), rp))
        if last_round or not redraw:
            break
        # 下一轮：只重画「不通过」，换种子，纯文生图
        nxt = rnd + 1
        nd = os.path.join(a.out, "round%d" % nxt)
        os.makedirs(nd, exist_ok=True)
        new_doc, missing = make_redraw_jobs(cur_jobs_doc, redraw, cur_dir, nd, nxt, a.seed_offset)
        if not new_doc["jobs"]:
            print("没有可自动重画的任务（检查项找不到对应 jobs）。停止重画。")
            break
        jp = os.path.join(nd, "jobs_round%d.json" % nxt)
        with open(jp, "w", encoding="utf-8") as f:
            json.dump(new_doc, f, ensure_ascii=False, indent=2)
        # 校对清单：沿用原检查项，换成新文件名
        src_items = {it["id"]: it for it in Q.load_checks(cur_checks)[1]}
        new_items = []
        for nj, x in zip(new_doc["jobs"], [x for x in redraw if x["job_id"] in job_index(cur_jobs_doc)]):
            it = dict(src_items[x["id"]])
            it["file"] = os.path.join("images", nj["out_name"])
            it.pop("human", None)
            new_items.append(it)
        cp = os.path.join(nd, "checks_round%d.json" % nxt)
        with open(cp, "w", encoding="utf-8") as f:
            json.dump({"items": new_items}, f, ensure_ascii=False, indent=2)
        gen = G.generate(jp, nd, ports, a.host, None, False, a.config, False)
        if gen.get("failed"):
            raise SystemExit("重画出图失败: %s" % [x["id"] for x in gen["failed"]])
        cur_checks, cur_dir, cur_jobs_doc = cp, nd, new_doc

    summary["final_screen"] = final_state
    with open(os.path.join(a.out, "pipeline_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print("完成。汇总:", os.path.join(a.out, "pipeline_summary.json"))
    print(Q.NOTE_NOT_FINAL)
    return 1 if qc_failed else 0


if __name__ == "__main__":
    sys.exit(main())
