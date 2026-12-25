"""Local Audio Bridge - downloads reference audio on YOUR internet (no cloud bot blocks) for the Fleet Studio website.
Listens only on 127.0.0.1:7871. The website asks it for the audio of a YouTube URL and sends the file to the cloud.
It also analyses a simulation video for Reference mode (/analyse): an MP4 you choose, or a YouTube URL (needs yt-dlp).
The analysis is code only (OpenCV/FFmpeg) and runs on this PC; reports are kept in out/reference/."""
import glob
import os
import re
import shutil
import json
import sys
import tempfile
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, unquote, urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "runner", "sims"))
sys.path.insert(1, os.path.join(os.path.dirname(HERE), "runner", "studio3d"))
REPORTS = os.path.join(os.path.dirname(HERE), "out", "reference")
PORT = 7871
MAX_MP4 = 2 * 1024 ** 3


def ytdlp():
    try:
        import yt_dlp
        return yt_dlp
    except ImportError:
        raise RuntimeError("yt-dlp is not installed on this PC: run  pip install yt-dlp  once, or choose the MP4 file instead")
OK_URL = re.compile(r"^https://(www\.|m\.)?(youtube\.com|youtu\.be)/")


class H(BaseHTTPRequestHandler):
    def _cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Private-Network", "true")
        self.send_header("Access-Control-Allow-Headers", "*")
        self.send_header("Access-Control-Expose-Headers", "X-Filename")

    def do_OPTIONS(self):
        self.send_response(204); self._cors(); self.end_headers()

    def _text(self, code, t):
        b = t.encode()
        self.send_response(code); self._cors()
        self.send_header("Content-Type", "text/plain; charset=utf-8"); self.send_header("Content-Length", str(len(b)))
        self.end_headers(); self.wfile.write(b)

    def _analyse(self, mp4, name):
        import reference
        out = os.path.join(REPORTS, time.strftime("%Y%m%d-%H%M%S"))
        rep = reference.analyse(mp4, out, log=lambda s: print(s, flush=True))
        rep["source"] = name
        rep["report_folder"] = out
        b = json.dumps(rep).encode()
        self.send_response(200); self._cors()
        self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b)))
        self.end_headers(); self.wfile.write(b)

    def _idea(self, src, name=None, style=""):
        """the idea of a 3D physics video (which settings change, how many rounds, how long): only numbers, no pictures"""
        if style == "sims":                                  # 2D simulations: the kinds of scenes, from chapter names, texts and preview pictures
            import worldplan
            rep = worldplan.from_url(src, log=lambda s: print(s, flush=True))
        else:
            import lab_ref
            rep = lab_ref.analyse(src, log=lambda s: print(s, flush=True))
        rep["source"] = name or rep["source"]
        b = json.dumps(rep).encode()
        self.send_response(200); self._cors()
        self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b)))
        self.end_headers(); self.wfile.write(b)

    def do_POST(self):
        if urlparse(self.path).path not in ("/analyse", "/idea"):
            return self._text(404, "not found")
        n = int(self.headers.get("Content-Length") or 0)
        if not 0 < n <= MAX_MP4:
            return self._text(400, "send one video file (at most 2 GB)")
        tmp = tempfile.mkdtemp(prefix="bridge_")
        try:
            mp4 = os.path.join(tmp, "reference.mp4")
            with open(mp4, "wb") as f:
                left = n
                while left:
                    b = self.rfile.read(min(left, 1 << 20))
                    if not b:
                        break
                    f.write(b); left -= len(b)
            if urlparse(self.path).path == "/idea":
                return self._idea(mp4, os.path.basename(unquote(self.headers.get("X-Filename") or "video.mp4")))
            self._analyse(mp4, os.path.basename(unquote(self.headers.get("X-Filename") or "video.mp4")))
        except Exception as e:  # noqa: BLE001
            self._text(500, str(e)[:300])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def do_GET(self):
        u = urlparse(self.path)
        if u.path == "/ping":
            return self._text(200, "ok")
        if u.path not in ("/audio", "/analyse", "/idea"):
            return self._text(404, "not found")
        url = (parse_qs(u.query).get("url") or [""])[0]
        if not OK_URL.match(url):
            return self._text(400, "only YouTube links")
        if u.path == "/idea":
            try:
                return self._idea(url, style=(parse_qs(u.query).get("style") or [""])[0])
            except Exception as e:  # noqa: BLE001
                return self._text(500, str(e)[:300])
        tmp = tempfile.mkdtemp(prefix="bridge_")
        if u.path == "/analyse":
            try:
                print("downloading video for analysis:", url, flush=True)
                with ytdlp().YoutubeDL({"quiet": True, "no_warnings": True, "format": "bv*[height<=720][ext=mp4]+ba[ext=m4a]/b[height<=720]/b",
                                        "merge_output_format": "mp4", "outtmpl": os.path.join(tmp, "ref.%(ext)s")}) as y:
                    info = y.extract_info(url, download=True)
                f = [p for p in glob.glob(os.path.join(tmp, "ref.*")) if not p.endswith(".part")][0]
                self._analyse(f, (info or {}).get("title") or url)
            except Exception as e:  # noqa: BLE001
                self._text(500, str(e)[:300])
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
            return
        try:
            print("downloading audio:", url, flush=True)
            with ytdlp().YoutubeDL({"quiet": True, "no_warnings": True, "format": "bestaudio[ext=m4a]/bestaudio",
                                   "outtmpl": os.path.join(tmp, "audio.%(ext)s")}) as y:
                y.download([url])
            f = [p for p in glob.glob(os.path.join(tmp, "audio.*")) if not p.endswith(".part")][0]
            size = os.path.getsize(f)
            self.send_response(200); self._cors()
            self.send_header("Content-Type", "application/octet-stream"); self.send_header("Content-Length", str(size))
            self.send_header("X-Filename", os.path.basename(f)); self.end_headers()
            with open(f, "rb") as fh:
                shutil.copyfileobj(fh, self.wfile)
            print(f"  sent {size / 1048576:.1f} MB", flush=True)
        except Exception as e:  # noqa: BLE001
            self._text(500, str(e)[:300])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    print(f"Local Audio Bridge running on http://127.0.0.1:{PORT}  - keep this window open while you use Fleet Studio.")
    ThreadingHTTPServer(("127.0.0.1", PORT), H).serve_forever()
