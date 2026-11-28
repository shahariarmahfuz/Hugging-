"""Compact mobile-friendly HTTPS + Cloudflare Tunnel bridge for Colab (TPU/GPU) & Kaggle."""
import base64, gzip, hmac, json, os, re, secrets, subprocess, threading, time, urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

PORT = int(os.environ.get("BRIDGE_PORT", "8765"))
TOK = os.environ.get("BRIDGE_TOKEN") or secrets.token_urlsafe(20)
WD = "/kaggle/working" if os.path.isdir("/kaggle/working") else ("/content" if os.path.isdir("/content") else os.getcwd())
CF, CFLOG, JOBS = os.path.join(WD, "cloudflared"), os.path.join(WD, "cf.log"), {}


class Srv(ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


class H(BaseHTTPRequestHandler):
    """Minimal authenticated handler compatible with colab_bridge_client.py."""
    protocol_version = "HTTP/1.0"
    def log_message(self, *a): return
    def _auth(self): return hmac.compare_digest(self.headers.get("Authorization", ""), f"Bearer {TOK}")
    def _j(self, s, d):
        b = json.dumps(d, ensure_ascii=False).encode()
        self.send_response(s); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        if not self._auth(): return self._j(401, {"ok": False})
        u = urllib.parse.urlparse(self.path)
        if u.path == "/health": return self._j(200, {"ok": True, "cwd": WD, "tpu": os.environ.get("COLAB_TPU_ADDR", "")})
        if u.path == "/job_status":
            qs = urllib.parse.parse_qs(u.query); jid = (qs.get("job_id") or [""])[0]; tb = int((qs.get("tail") or ["4000"])[0])
            job = JOBS.get(jid)
            if not job: return self._j(404, {"ok": False})
            rc = job["p"].poll(); txt = open(job["l"], "rb").read()[-tb:].decode("utf-8", "replace") if os.path.exists(job["l"]) else ""
            return self._j(200, {"ok": True, "job_id": jid, "pid": job["p"].pid, "running": rc is None, "returncode": rc, "log_tail": txt})
        self._j(404, {"ok": False})

    def do_POST(self):
        if not self._auth(): return self._j(401, {"ok": False})
        p = urllib.parse.urlparse(self.path)
        d = json.loads((self.rfile.read(int(self.headers.get("Content-Length", "0") or 0)) or b"{}").decode())
        if p.path == "/exec":
            cwd = d.get("cwd") if d.get("cwd") and os.path.isdir(d.get("cwd")) else WD
            r = subprocess.run(["bash", "-lc", d.get("cmd", "")], cwd=cwd, capture_output=True, text=True, timeout=float(d.get("timeout") or 120))
            return self._j(200, {"ok": r.returncode == 0, "returncode": r.returncode, "stdout": r.stdout[-32000:], "stderr": r.stderr[-16000:]})
        if p.path == "/upload":
            dst = d["path"]; raw = base64.b64decode(d["b64_content"])
            raw = gzip.decompress(raw) if d.get("gzip") else raw
            os.makedirs(os.path.dirname(os.path.abspath(dst)), exist_ok=True); open(dst, "wb").write(raw)
            if d.get("mode"): os.chmod(dst, int(str(d["mode"]), 8) if isinstance(d["mode"], str) else int(d["mode"]))
            return self._j(200, {"ok": True, "path": dst, "bytes": len(raw)})
        if p.path == "/start_job":
            jid = d.get("job_id") or "job"; lp = d.get("log_path") or os.path.join(WD, f"{jid}.log")
            cwd = d.get("cwd") if d.get("cwd") and os.path.isdir(d.get("cwd")) else WD
            os.makedirs(os.path.dirname(os.path.abspath(lp)), exist_ok=True); lf = open(lp, "w")
            proc = subprocess.Popen(["bash", "-lc", d["cmd"]], cwd=cwd, stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
            lf.close(); JOBS[jid] = {"p": proc, "l": lp}; return self._j(200, {"ok": True, "job_id": jid, "pid": proc.pid, "log_path": lp})
        self._j(404, {"ok": False})


if __name__ == "__main__":
    print("Starting bridge...", flush=True)
    if "_BSRV" in globals():
        try: globals()["_BSRV"].shutdown(); globals()["_BSRV"].server_close()
        except Exception: pass
    try: srv = Srv(("127.0.0.1", PORT), H)
    except OSError: srv = Srv(("127.0.0.1", 0), H)
    globals()["_BSRV"] = srv; active_port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    if os.environ.get("BRIDGE_LOCAL_ONLY") == "1":
        print(f"LOCAL_BRIDGE_URL=http://127.0.0.1:{active_port}\nBRIDGE_TOKEN={TOK}", flush=True)
        while True: time.sleep(60)
    if not os.path.isfile(CF): subprocess.run(["curl", "-fsSL", "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64", "-o", CF], check=True)
    os.chmod(CF, 0o755); subprocess.run(["pkill", "-f", "cloudflared.*127.0.0.1:"], check=False); time.sleep(1)
    for _ in range(3):
        with open(CFLOG, "w") as lf: p = subprocess.Popen([CF, "tunnel", "--url", f"http://127.0.0.1:{active_port}", "--no-autoupdate"], stdin=subprocess.DEVNULL, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)
        for _ in range(30):
            txt = open(CFLOG, errors="replace").read() if os.path.exists(CFLOG) else ""; m = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com", txt)
            if m and "Registered tunnel connection" in txt:
                print(f"BRIDGE_URL={m.group(0)}\nBRIDGE_TOKEN={TOK}", flush=True); break
            time.sleep(1)
        else: time.sleep(10); continue
        break
    try:
        while True: time.sleep(60)
    except KeyboardInterrupt:
        pass
