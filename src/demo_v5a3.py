"""【V5A3】互動式 demo：在瀏覽器選歌、切 n 填 m、直接錄自由哼唱，聽補全結果。

    python src/demo_v5a3.py runs/<run>                 # 然後用瀏覽器開 http://localhost:8765
    python src/demo_v5a3.py runs/<run> --port 9000

在遠端機器上跑時，用 VS Code 的「連接埠」轉送，或 ssh -L 8765:localhost:8765 <主機>，再開 http://localhost:8765。
瀏覽器只允許在 localhost 或 https 使用麥克風，所以不要直接開遠端 IP。

只用 Python 標準函式庫；伺服器只綁在本機。每次結果存在 --out/<編號>/（預設 runs/demo_v5a3），只留最近 --keep 份。
錄音只用來算這次的結果，不會另外存檔。命令列版本見 src/infer_v5a3.py。
"""
import argparse
import itertools
import json
import shutil
import sys
import tempfile
import threading
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from dataloader.POPloader_v5a3 import HOLD, MEL  # noqa: E402
from src.generate_v5a3 import parts_of, render, write_wav  # noqa: E402
from src.infer_v5a3 import EMPTY, EditError, Editor, read_recording, song_bpm  # noqa: E402

PAGE = Path(__file__).with_suffix(".html")
TYPES = {".wav": "audio/wav", ".mid": "audio/midi", ".png": "image/png", ".json": "application/json"}
MAX_BODY = 60 * 48000 * 2 * 2 + 1024            # 60 秒、最高 96 kHz、16-bit 單聲道


class App:
    def __init__(self, editor, out, keep, context):
        self.ed, self.out, self.keep, self.context = editor, Path(out), keep, context
        self.out.mkdir(parents=True, exist_ok=True)
        used = [int(p.name) for p in self.out.iterdir() if p.is_dir() and p.name.isdigit()]
        self.ids, self.lock = itertools.count(max(used, default=0) + 1), threading.Lock()   # 一次只跑一個，GPU 與 pyplot 都不能並行

    def new_dir(self):
        d = self.out / f"{next(self.ids):05d}"
        d.mkdir()
        old = sorted(p for p in self.out.iterdir() if p.is_dir() and p.name.isdigit())
        for p in old[:-self.keep]:
            shutil.rmtree(p, ignore_errors=True)
        return d

    def info(self, q, body):
        return {"model": f"{self.ed.version}，訓練時填 {'、'.join(map(str, self.ed.trained_bars))} 小節",
                "songs": sorted(s for s, v in self.ed.songs.items() if v)}

    def song(self, q, body):
        sid, segs = self.ed.song(q["id"])
        return {"bpm": song_bpm(sid, self.ed.root),
                "segments": [[bool((b[:, MEL] < HOLD).any()) for b in s["tokens"]] for s in segs]}

    def listen(self, q, body):
        """切口前後各 context 小節；要切掉的地方留白。"""
        sid, segs = self.ed.song(q["id"])
        j, s = self.ed.locate(sid, int(q["bar"]))
        tok, n, c = segs[j]["tokens"].copy(), int(q["n"]), self.context
        if n < 0 or s + n > len(tok):
            raise EditError("切口超出這一段的長度")
        tok[s:s + n] = EMPTY
        seq = tok[max(0, s - c):s + n + c].reshape(-1, 4)
        with self.lock:
            d = self.new_dir()
            write_wav(d / "context.wav", render(parts_of(seq), song_bpm(sid, self.ed.root), len(seq)))
        return {"url": f"/files/{d.name}/context.wav"}

    def run(self, q, body):
        with self.lock:
            rec = None
            if body:
                with tempfile.NamedTemporaryFile(suffix=".wav") as f:
                    f.write(body)
                    f.flush()
                    try:
                        rec = read_recording(f.name)
                    except Exception as e:
                        traceback.print_exc()
                        raise EditError(f"讀不到錄音內容（{type(e).__name__}）") from None
            res = self.ed.edit(q["id"], int(q["bar"]), int(q["n"]), int(q["m"]), rec, chord=q.get("chord", "keep"),
                               temperature=min(2.0, max(0.1, float(q.get("temperature", 0.2)))), seed=abs(int(q.get("seed", 0))))
            d = self.new_dir()
            files = self.ed.save(res, d, self.context)
        return {"base": f"/files/{d.name}/", "clips": [{"label": a, "name": b} for a, b in files],
                "shift": res["shift"], "warn": res["warn"]}


def make_handler(app):
    routes = {("GET", "/api/info"): app.info, ("GET", "/api/song"): app.song, ("GET", "/api/context"): app.listen,
              ("POST", "/api/run"): app.run}

    class Handler(BaseHTTPRequestHandler):
        def send(self, code, data, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def json(self, code, obj):
            self.send(code, json.dumps(obj, ensure_ascii=False).encode(), "application/json; charset=utf-8")

        def handle_any(self):
            url = urlparse(self.path)
            size = int(self.headers.get("Content-Length") or 0)
            if size > MAX_BODY:
                self.close_connection = True
                return self.json(413, {"error": "錄音太大，請縮短到 60 秒以內"})
            body = self.rfile.read(size) if size else b""
            fn = routes.get((self.command, url.path))
            if fn:
                try:
                    return self.json(200, fn({k: v[0] for k, v in parse_qs(url.query).items()}, body))
                except EditError as e:
                    return self.json(400, {"error": str(e)})
                except (KeyError, ValueError):
                    traceback.print_exc()
                    return self.json(400, {"error": "輸入不完整或不是數字"})
                except Exception as e:
                    traceback.print_exc()
                    return self.json(500, {"error": f"伺服器錯誤：{type(e).__name__}，詳情見終端機"})
            if self.command == "GET" and url.path == "/":
                return self.send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            if self.command == "GET" and url.path.startswith("/files/"):
                f, base = (app.out / url.path[len("/files/"):]).resolve(), app.out.resolve()
                if f.is_relative_to(base) and f.is_file() and f.suffix in TYPES:
                    return self.send(200, f.read_bytes(), TYPES[f.suffix])
            self.json(404, {"error": "找不到"})

        do_GET = do_POST = handle_any

        def log_message(self, fmt, *a):
            if "/api/run" in str(a[0]):
                super().log_message(fmt, *a)

    return Handler


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--context", type=int, default=2, help="試聽時前後各留幾小節")
    p.add_argument("--keep", type=int, default=30, help="保留最近幾份結果")
    p.add_argument("--data-root", type=Path, help="不給就用 --dataset 的預設位置")
    p.add_argument("--dataset", choices=["pop909", "pop909_cl"], help="歌從哪個資料集讀；預設照 checkpoint")
    p.add_argument("--out", type=Path, default=ROOT / "runs" / "demo_v5a3")
    a = p.parse_args()
    app = App(Editor(a.checkpoint, a.data_root, dataset=a.dataset), a.out, max(2, a.keep), a.context)
    server = ThreadingHTTPServer(("127.0.0.1", a.port), make_handler(app))
    print(f"模型 {app.ed.version}（{app.ed.device}）。用瀏覽器開 http://localhost:{a.port}，Ctrl+C 結束", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已結束")


if __name__ == "__main__":
    main()
