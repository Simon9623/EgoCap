#!/usr/bin/env python3
"""把樹莓派上錄好的 session 拉回本機 data/raw/ (rsync over ssh, 中斷可續傳)。

只拉已完成的 session (有 meta.json); 沒有 meta.json = 正在錄或錄影中斷, 預設跳過。
本機已經有、而且內容相同的 session 不會重傳。

用法:
  python3 tools/pull_pi.py --list                 # 列出樹莓派上的 session (與本機狀態)
  python3 tools/pull_pi.py                        # 拉所有本機還沒有的 session
  python3 tools/pull_pi.py 20261030_130817 ...    # 只拉指定的 session
  python3 tools/pull_pi.py --delete               # 拉完並驗證一致後, 刪掉樹莓派上的那幾個 session
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from egocap import RAW_ROOT  # noqa: E402

# 在樹莓派上執行: 列出每個 session 的完成狀態、大小、長度
REMOTE_LIST = r"""
import json, sys
from pathlib import Path
raw = Path(sys.argv[1]).expanduser()
out = []
for d in sorted(p for p in raw.iterdir() if p.is_dir()) if raw.is_dir() else []:
    s = {"name": d.name, "bytes": sum(f.stat().st_size for f in d.rglob("*") if f.is_file())}
    try:
        m = json.loads((d / "meta.json").read_text())
        s.update(done=True, dur=m.get("duration_s"), frames=m.get("frames"), usb="usb_camera" in m)
    except Exception:
        s["done"] = False
    out.append(s)
print(json.dumps(out))
"""


def ssh(host, cmd, **kw):
    return subprocess.run(["ssh", "-o", "ConnectTimeout=10", host, cmd], text=True, **kw)


def remote_sessions(host, remote_dir):
    r = ssh(host, "python3 - %s" % remote_dir, input=REMOTE_LIST, capture_output=True)
    if r.returncode != 0:
        sys.exit("連不到樹莓派 %s: %s" % (host, r.stderr.strip()))
    return json.loads(r.stdout)


def rsync(host, remote_dir, name, local_root, dry_run=False):
    """dry_run=True 時回傳還有差異的檔案清單 (空 = 本機與樹莓派一致)。"""
    cmd = ["rsync", "-a", "--partial", "--itemize-changes" if dry_run else "--info=progress2",
           "%s:%s/%s/" % (host, remote_dir, name), str(local_root / name) + "/"]
    if dry_run:
        r = subprocess.run(cmd[:1] + ["-n", "--checksum"] + cmd[1:], text=True, capture_output=True)
        if r.returncode != 0:
            raise RuntimeError(r.stderr.strip())
        return [ln for ln in r.stdout.splitlines() if ln and not ln.startswith(".d")]
    subprocess.run(cmd, check=True)
    return []


def gb(n):
    return "%.2f GB" % (n / 1e9)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sessions", nargs="*", help="只拉這些 session (不給 = 全部本機還沒有的)")
    ap.add_argument("--host", default="egocap@egocap.local", help="樹莓派 ssh 位址")
    ap.add_argument("--remote-dir", default="~/EgoCap_V3/data/raw", help="樹莓派上的 data/raw")
    ap.add_argument("--out-root", type=Path, default=RAW_ROOT, help="本機存放位置")
    ap.add_argument("--list", action="store_true", help="只列出, 不拉")
    ap.add_argument("--include-incomplete", action="store_true", help="沒有 meta.json 的 session 也拉 (錄影中斷時)")
    ap.add_argument("--delete", action="store_true", help="拉完並以 checksum 驗證一致後, 刪掉樹莓派上的 session")
    args = ap.parse_args()
    if shutil.which("rsync") is None:
        sys.exit("本機找不到 rsync: sudo apt install rsync")

    remote = remote_sessions(args.host, args.remote_dir)
    if not remote:
        print("樹莓派 %s:%s 沒有 session" % (args.host, args.remote_dir))
        return
    local = {p.name for p in args.out_root.iterdir() if p.is_dir()} if args.out_root.is_dir() else set()

    print("樹莓派 %s 上的 session:" % args.host)
    for s in remote:
        state = ("%5.1f s %5s 幀%s" % (s["dur"] or 0, s["frames"], " +USB" if s["usb"] else "")) if s["done"] \
            else "未完成 (錄影中或中斷)"
        print("  %s  %9s  %-24s %s" % (s["name"], gb(s["bytes"]), state, "[本機已有]" if s["name"] in local else ""))
    if args.list:
        return

    by_name = {s["name"]: s for s in remote}
    if args.sessions:
        missing = [n for n in args.sessions if n not in by_name]
        if missing:
            sys.exit("樹莓派上沒有: %s" % " ".join(missing))
        todo = [by_name[n] for n in args.sessions]
    else:
        todo = [s for s in remote if s["name"] not in local]
    skipped = [s["name"] for s in todo if not s["done"] and not args.include_incomplete]
    todo = [s for s in todo if s["done"] or args.include_incomplete]
    if skipped:
        print("跳過未完成的 session (要拉請加 --include-incomplete): %s" % " ".join(skipped))
    if not todo and not args.delete:
        print("沒有要拉的 session")
        return

    args.out_root.mkdir(parents=True, exist_ok=True)
    pulled = []
    for i, s in enumerate(todo, 1):
        print("\n[%d/%d] %s (%s) -> %s" % (i, len(todo), s["name"], gb(s["bytes"]), args.out_root / s["name"]))
        try:
            rsync(args.host, args.remote_dir, s["name"], args.out_root)
            pulled.append(s["name"])
        except subprocess.CalledProcessError as e:
            print("[warn] %s 傳輸失敗 (exit %d), 再跑一次會續傳" % (s["name"], e.returncode))

    if args.delete:
        # 指定 session 時只刪指定的; 否則刪這次拉的 + 本機早就有的 (都要先驗證一致)
        cands = [n for n in (args.sessions or [s["name"] for s in remote if s["name"] in local] + pulled)
                 if by_name[n]["done"] or args.include_incomplete]
        print()
        for name in cands:
            diff = rsync(args.host, args.remote_dir, name, args.out_root, dry_run=True)
            if diff:
                print("[warn] %s 本機與樹莓派不一致, 不刪除: %s" % (name, ", ".join(diff[:5])))
                continue
            ssh(args.host, "rm -rf %s/%s" % (args.remote_dir, name), check=True)
            print("已刪除樹莓派上的 %s (本機已驗證)" % name)

    print("\n完成: 拉了 %d 個 session 到 %s" % (len(pulled), args.out_root))


if __name__ == "__main__":
    main()
