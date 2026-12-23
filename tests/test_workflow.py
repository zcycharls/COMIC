# -*- coding: utf-8 -*-
"""CLI behavior checks for the local manga workflow. No GPU, ComfyUI, or Ollama required."""
import json, os, socket, struct, subprocess, sys, tempfile, threading, unittest, zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = sys.executable
SCRIPTS = os.path.join(ROOT, "scripts")
BASE_CONFIG = os.path.join(ROOT, "config", "wai_v17_baseline.json")


def child_env():
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def run_script(name, args, cwd=None):
    cmd = [PY, os.path.join(SCRIPTS, name)] + list(args)
    return subprocess.run(
        cmd, cwd=cwd or ROOT, capture_output=True, text=True,
        encoding="utf-8", errors="replace", env=child_env(),
    )


def closed_port():
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return port


def write_isolated_config(path, comfy_ports=None, ollama_port=None):
    with open(BASE_CONFIG, encoding="utf-8") as f:
        cfg = json.load(f)
    ports = comfy_ports or [closed_port(), closed_port()]
    cfg["ports"] = list(ports)
    cfg["comfy_host"] = "127.0.0.1"
    cfg["ollama_url"] = "http://127.0.0.1:%d" % (ollama_port or closed_port())
    cfg["ollama_exe"] = os.path.join(os.path.dirname(path), "no-ollama")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(cfg, f)
    return cfg


def write_png(path):
    def chunk(tag, data):
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    raw = b"\x00\x00"
    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 0, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b"")
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "wb") as f:
        f.write(png)


class ComfyHandler(BaseHTTPRequestHandler):
    freed = []
    vram_free = 2 * 1024 ** 3
    vram_total = 20 * 1024 ** 3

    def log_message(self, fmt, *args):
        return

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith("/system_stats"):
            self._json({
                "devices": [{
                    "name": "mock",
                    "vram_free": self.vram_free,
                    "vram_total": self.vram_total,
                }]
            })
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n else b"{}"
        if self.path.startswith("/free"):
            payload = json.loads(raw.decode("utf-8") or "{}")
            type(self).freed.append(payload)
            type(self).vram_free = int(0.9 * self.vram_total)
            self.send_response(200)
            self.end_headers()
            return
        self.send_response(404)
        self.end_headers()


class OllamaHandler(BaseHTTPRequestHandler):
    chats = []

    def log_message(self, fmt, *args):
        return

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith("/api/tags"):
            self._json({"models": [{"name": "qwen3.6:35b"}]})
            return
        if self.path.startswith("/api/ps"):
            self._json({"models": []})
            return
        self.send_response(404)
        self.end_headers()

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(n) if n else b"{}"
        if self.path.startswith("/api/chat"):
            type(self).chats.append(json.loads(raw.decode("utf-8")))
            self._json({
                "message": {"content": json.dumps({"结论": "通过", "看到了什么": "mock", "理由": "mock"}, ensure_ascii=False)},
                "load_duration": 0, "prompt_eval_duration": 0, "eval_duration": 0,
            })
            return
        if self.path.startswith("/api/generate"):
            self._json({"done": True})
            return
        self.send_response(404)
        self.end_headers()


def start_server(handler):
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    httpd.thread = t
    return httpd


class WorkflowTests(unittest.TestCase):
    def test_check_services_fails_when_comfy_and_ollama_are_down(self):
        root = tempfile.mkdtemp(prefix="comic_svc_down_")
        cfg = os.path.join(root, "cfg.json")
        write_isolated_config(cfg)
        r = run_script("check_services.py", ["--config", cfg])
        self.assertNotEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("DOWN", r.stdout)

    def test_pipeline_only_filters_qc_as_well_as_generate(self):
        root = tempfile.mkdtemp(prefix="comic_only_dry_")
        cfg = os.path.join(root, "cfg.json")
        write_isolated_config(cfg)
        r = run_script("run_pipeline.py", [
            "--jobs", "examples/jobs_sample.json",
            "--checks", "examples/checks_sample.json",
            "--out", os.path.join(root, "out"),
            "--only", "P06_03,P09_03",
            "--config", cfg,
            "--dry-run",
        ])
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertIn("待出 2", r.stdout)
        self.assertIn("检查 2 项", r.stdout)
        self.assertNotIn("P09_02", r.stdout.split("== 第 0 轮校对 ==")[-1])
        self.assertNotIn("P10_02", r.stdout.split("== 第 0 轮校对 ==")[-1])

    def test_local_qc_missing_images_exit_nonzero(self):
        root = tempfile.mkdtemp(prefix="comic_qc_missing_")
        cfg = os.path.join(root, "cfg.json")
        write_isolated_config(cfg)
        out = os.path.join(root, "qc")
        r = run_script("local_qc.py", [
            "--checks", "examples/checks_sample.json",
            "--images", os.path.join(root, "no_images"),
            "--out", out,
            "--config", cfg,
        ])
        self.assertNotEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertTrue(os.path.exists(os.path.join(out, "qc_qwen3.6_35b.md")))

    def test_local_qc_request_error_exit_nonzero(self):
        root = tempfile.mkdtemp(prefix="comic_qc_req_")
        write_png(os.path.join(root, "images", "panels", "P06_03.png"))
        checks = os.path.join(root, "checks.json")
        with open(checks, "w", encoding="utf-8") as f:
            json.dump({"items": [{"id": "P06_03", "file": "panels/P06_03.png", "checks": ["x"]}]}, f)
        cfg_path = os.path.join(root, "cfg.json")
        cfg = write_isolated_config(cfg_path)
        self.assertNotIn(11434, cfg["ports"])
        self.assertNotIn(8188, cfg["ports"])
        self.assertNotIn(8189, cfg["ports"])
        self.assertNotIn(":11434", cfg["ollama_url"])
        r = run_script("local_qc.py", [
            "--checks", checks,
            "--images", os.path.join(root, "images"),
            "--out", os.path.join(root, "qc"),
            "--config", cfg_path,
        ])
        self.assertNotEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_regression_qc_default_out_is_not_examples_qc(self):
        r = run_script("local_qc.py", [
            "--checks", "examples/checks_qc_trial_regression.json",
            "--dry-run",
        ])
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertNotIn(os.path.join("examples", "qc"), r.stdout.replace("\\", "/"))
        self.assertIn("runs", r.stdout)

    def test_qc_unloads_comfy_before_ollama_chat(self):
        ComfyHandler.freed = []
        ComfyHandler.vram_free = 2 * 1024 ** 3
        OllamaHandler.chats = []
        comfy = start_server(ComfyHandler)
        ollama = start_server(OllamaHandler)
        self.addCleanup(comfy.server_close)
        self.addCleanup(comfy.shutdown)
        self.addCleanup(ollama.server_close)
        self.addCleanup(ollama.shutdown)
        root = tempfile.mkdtemp(prefix="comic_free_")
        write_png(os.path.join(root, "images", "a.png"))
        checks = os.path.join(root, "checks.json")
        with open(checks, "w", encoding="utf-8") as f:
            json.dump({"items": [{"id": "A", "file": "a.png", "checks": ["x"]}]}, f)
        cfg = os.path.join(root, "cfg.json")
        write_isolated_config(
            cfg,
            comfy_ports=[comfy.server_address[1]],
            ollama_port=ollama.server_address[1],
        )
        r = run_script("local_qc.py", [
            "--checks", checks,
            "--images", os.path.join(root, "images"),
            "--out", os.path.join(root, "qc"),
            "--config", cfg,
        ])
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)
        self.assertTrue(ComfyHandler.freed, "ComfyUI /free was not called before QC")
        self.assertTrue(ComfyHandler.freed[0].get("unload_models"))
        self.assertTrue(OllamaHandler.chats, "Ollama chat was not called")
        self.assertGreaterEqual(ComfyHandler.vram_free, int(0.7 * ComfyHandler.vram_total))


if __name__ == "__main__":
    unittest.main()
