#!/usr/bin/env python3
"""樹莓派上的簡易錄影後端: 用手機瀏覽器 (http://192.168.4.1/) 開始/停止 01_record.py --headless。

只用標準函式庫 (Python 3.7 可跑)。錄影以子行程執行,停止時送 SIGINT 讓 01_record.py 正常收尾
(寫 meta.json、改 mp4 FPS)。樹莓派沒有 RTC 且 AP 模式下沒網路對時,所以開始錄影時會用手機的時間校正系統時鐘。

用法: python3 tools/pi_server.py [--port 80] [--serial <RealSense 序號>]
"""
import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
LOCK = threading.Lock()
STATE = {"proc": None, "t_start": None, "session": None, "log": deque(maxlen=40), "exit": None}
ARGS = None


def _reader(proc):
    for line in proc.stdout:
        line = line.rstrip()
        STATE["log"].append(line)
        if "->" in line and "開始錄影" in line:
            STATE["session"] = line.split("->")[1].split()[0]
    proc.wait()
    STATE["exit"] = proc.returncode


def running():
    p = STATE["proc"]
    return p is not None and p.poll() is None


def sync_clock(phone_ms):
    """手機時間與系統時間差超過 30 s 才校正 (需要 sudo 免密碼, pi 預設可以)。"""
    try:
        if abs(phone_ms / 1000.0 - time.time()) > 30:
            subprocess.run(["sudo", "-n", "date", "-s", "@%d" % (phone_ms // 1000)],
                           stdout=subprocess.DEVNULL, check=True)
            return True
    except Exception as e:
        STATE["log"].append("[warn] 校正時鐘失敗: %s" % e)
    return False


def usb_cams():
    """可用的 USB (UVC) 相機: /dev/v4l/by-id/ 下的 ...-video-index0, 排除 RealSense 自己的節點。"""
    out = []
    by_id = Path("/dev/v4l/by-id")
    for p in sorted(by_id.glob("*-video-index0")) if by_id.is_dir() else []:
        if "RealSense" in p.name:
            continue
        name = p.name[len("usb-"):] if p.name.startswith("usb-") else p.name
        name = name[:-len("-video-index0")].replace("_", " ")
        out.append({"path": str(p), "name": "%s (%s)" % (name, os.path.realpath(str(p)))})
    return out


def start(opts):
    with LOCK:
        if running():
            return {"ok": False, "error": "已經在錄影"}
        if opts.get("phone_ms"):
            sync_clock(int(opts["phone_ms"]))
        cmd = [sys.executable, "-u", str(ROOT / "01_record.py"), "--headless"]
        if ARGS.serial:
            cmd += ["--serial", ARGS.serial]
        if opts.get("exposure"):
            cmd += ["--exposure", str(float(opts["exposure"]))]
        if opts.get("usb_cam"):
            if opts["usb_cam"] not in [c["path"] for c in usb_cams()]:
                return {"ok": False, "error": "找不到 USB 相機 %s (請重新整理頁面)" % opts["usb_cam"]}
            cmd += ["--usb-cam", opts["usb_cam"]]
            try:
                if opts.get("usb_size"):
                    w, h = (int(v) for v in str(opts["usb_size"]).split("x"))
                    cmd += ["--usb-size", str(w), str(h)]
                if opts.get("usb_fps"):
                    cmd += ["--usb-fps", str(float(opts["usb_fps"]))]
            except ValueError:
                return {"ok": False, "error": "USB 相機解析度 / FPS 格式錯誤"}
        env = dict(os.environ, LD_LIBRARY_PATH=str(Path.home() / "lib"))
        STATE.update(session=None, exit=None, t_start=time.time())
        STATE["log"].clear()
        STATE["log"].append("$ " + " ".join(cmd[1:]))
        STATE["proc"] = subprocess.Popen(cmd, cwd=str(ROOT), env=env, stdout=subprocess.PIPE,
                                         stderr=subprocess.STDOUT, universal_newlines=True,
                                         start_new_session=True)
        threading.Thread(target=_reader, args=(STATE["proc"],), daemon=True).start()
    time.sleep(2.5)  # 讓相機開啟失敗時能立刻回報
    if not running():
        return {"ok": False, "error": "錄影程式已結束: " + (STATE["log"][-1] if STATE["log"] else "?")}
    return {"ok": True}


def stop():
    with LOCK:
        if not running():
            return {"ok": False, "error": "目前沒有在錄影"}
        STATE["proc"].send_signal(signal.SIGINT)
    try:
        STATE["proc"].wait(timeout=60)
    except subprocess.TimeoutExpired:
        STATE["proc"].kill()
    return {"ok": True}


def sessions(n=8):
    out = []
    for d in sorted((p for p in RAW.iterdir() if p.is_dir()), reverse=True)[:n] if RAW.is_dir() else []:
        info = {"name": d.name}
        try:
            m = json.loads((d / "meta.json").read_text())
            info.update(frames=m.get("frames"), dur=m.get("duration_s"), fps=m.get("measured_fps"))
            u = m.get("usb_camera")
            if u:
                info.update(usb_frames=u.get("frames"), usb_fps=u.get("measured_fps"))
        except Exception:
            info["incomplete"] = True
        out.append(info)
    return out


def status():
    du = shutil.disk_usage(str(RAW if RAW.is_dir() else ROOT))
    return {"recording": running(), "elapsed": round(time.time() - STATE["t_start"], 1) if running() else 0,
            "session": STATE["session"], "exit": STATE["exit"], "log": list(STATE["log"])[-12:],
            "free_gb": round(du.free / 1e9, 1), "usb_cams": usb_cams(),
            "sessions": sessions(), "time": time.strftime("%Y-%m-%d %H:%M:%S")}


PAGE = """<!doctype html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>EgoCap</title>
<style>
body{font-family:sans-serif;margin:0;padding:16px;background:#111;color:#eee}
button{width:100%;font-size:1.6em;padding:22px;border:0;border-radius:12px;margin:8px 0}
#go{background:#2a9d4a;color:#fff}#go.rec{background:#d33}
label{display:block;margin:8px 0}input[type=number]{width:6em;font-size:1em}
pre{background:#000;padding:8px;font-size:.75em;overflow:auto;white-space:pre-wrap}
.s{font-size:2em;text-align:center}.m{color:#999;font-size:.85em}
</style></head><body>
<div class="s" id="st">…</div>
<button id="go" onclick="toggle()">開始錄影</button>
<label>曝光 (留空 = 自動,例如 150) <input id="exp" type="number" min="1"></label>
<label><input id="usb" type="checkbox" onchange="usbui()"> 同時錄 USB 相機 (只錄 RGB)</label>
<div id="usbopt" style="display:none;margin-left:24px">
<label>裝置 <select id="usbdev"></select></label>
<label>解析度 <select id="usbsize"><option value="">驅動預設</option><option>640x480</option>
<option>1280x720</option><option>1920x1080</option></select></label>
<label>FPS <input id="usbfps" type="number" min="1" max="60" value="20"></label>
<div class="m" id="usbnone"></div></div>
<div class="m" id="info"></div>
<h4>最近錄影</h4><div id="ses" class="m"></div>
<h4>Log</h4><pre id="log"></pre>
<script>
let rec=false,usbkey='';
const $=id=>document.getElementById(id);
async function api(p,b){const r=await fetch(p,b?{method:'POST',body:JSON.stringify(b)}:{});return r.json()}
function usbui(){$('usbopt').style.display=$('usb').checked?'':'none'}
function usblist(cams){  // 清單有變才重建, 不打斷使用者的選擇
  const k=cams.map(c=>c.path).join('|');if(k===usbkey)return;usbkey=k;
  const d=$('usbdev'),cur=d.value;
  d.innerHTML=cams.map(c=>'<option value="'+c.path+'">'+c.name+'</option>').join('');
  if(cams.some(c=>c.path===cur))d.value=cur;
  $('usbnone').textContent=cams.length?'':'沒有偵測到 USB 相機 (RealSense 以外)'}
async function toggle(){
  const g=$('go');g.disabled=true;let r;
  if(rec)r=await api('/stop',{});
  else if($('usb').checked&&!$('usbdev').value)r={ok:false,error:'沒有偵測到 USB 相機'};
  else r=await api('/start',{phone_ms:Date.now(),exposure:$('exp').value,
    usb_cam:$('usb').checked?$('usbdev').value:'',usb_size:$('usbsize').value,usb_fps:$('usbfps').value});
  if(!r.ok)alert(r.error);g.disabled=false;refresh()}
async function refresh(){
  try{const s=await api('/status');rec=s.recording;
  const g=document.getElementById('go');g.textContent=rec?'停止錄影':'開始錄影';g.className=rec?'rec':'';
  document.getElementById('st').textContent=rec?'● REC '+s.elapsed.toFixed(0)+' s':(s.exit?'已停止 (exit '+s.exit+')':'待機');
  document.getElementById('info').textContent='v3 · 剩餘空間 '+s.free_gb+' GB · 樹莓派時間 '+s.time;
  document.getElementById('log').textContent=s.log.join('\\n');
  document.getElementById('ses').innerHTML=s.sessions.map(x=>x.name+(x.incomplete?' (未完成)':' · '+x.dur+' s · '+x.frames+' 幀 · '+x.fps+' fps'
    +(x.usb_frames!=null?' · USB '+x.usb_frames+' 幀 '+x.usb_fps+' fps':''))).join('<br>');
  usblist(s.usb_cams);
  }catch(e){document.getElementById('st').textContent='連線中斷'}}
setInterval(refresh,1000);refresh();
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def _send(self, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else body.encode()
        self.send_response(200)
        self.send_header("Content-Type", ctype + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/status":
            self._send(json.dumps(status()))
        else:  # 任何其他路徑都回主頁 (也讓手機的 captive portal 檢查不會報錯)
            self._send(PAGE, "text/html")

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        try:
            opts = json.loads(self.rfile.read(n) or b"{}")
        except ValueError:
            opts = {}
        if self.path == "/start":
            self._send(json.dumps(start(opts)))
        elif self.path == "/stop":
            self._send(json.dumps(stop()))
        else:
            self._send(json.dumps({"ok": False, "error": "unknown"}))

    def log_message(self, *a):
        pass


def main():
    global ARGS
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=80)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--serial", help="RealSense 序號 (接多台時)")
    ARGS = ap.parse_args()
    srv = ThreadingHTTPServer((ARGS.host, ARGS.port), Handler)
    print("EgoCap 錄影後端: http://%s:%d/" % (ARGS.host, ARGS.port))
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        if running():
            stop()


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *a: (_ for _ in ()).throw(KeyboardInterrupt()))
    main()
