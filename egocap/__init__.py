"""EgoCap_V3 共用模組: RealSense D435F (彩色 + 硬體深度) + WiLoR 手部 3D (相機座標)。

匯入時把本地 WiLoR 放到 sys.path 最前面。
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
WILOR_DIR = ROOT / "WiLoR"
VIDIHAND_DIR = ROOT / "ViDiHand"  # ViDiHand2 (影片擴散模型手部重建), 02_process.py --hand-model vidihand 時才匯入
RAW_ROOT = ROOT / "data" / "raw"
PROCESSED_ROOT = ROOT / "data" / "processed"

if str(WILOR_DIR) not in sys.path:
    sys.path.insert(0, str(WILOR_DIR))


def find_sessions(root: Path, marker: str) -> list[Path]:
    """root 下所有 session (含 marker 檔的資料夾), 支援 root/<session> 與 root/<任務>/<session> (可多層)。"""
    if not root.is_dir():
        return []
    found = {p.parent for p in root.rglob(marker) if p.is_file()}
    return sorted(found, key=lambda p: (p.name, str(p)))  # session 名 = 時間戳, 依時間排序


def latest_session(root: Path, marker: str = "video.mp4") -> Path:
    sessions = find_sessions(root, marker)
    if not sessions:
        sys.exit(f"{root} 下沒有 session")
    return sessions[-1]


def session_rel(session: Path, root: Path) -> Path:
    """session 相對 root 的路徑 (例如 BANANA/20261104_152457); 不在 root 下時只取資料夾名。"""
    try:
        return session.resolve().relative_to(root.resolve())
    except ValueError:
        return Path(session.name)


def add_session_args(ap, root: Path, what: str) -> None:
    """02/03/04 共用的 session 選擇參數。"""
    ap.add_argument("sessions", nargs="*", type=Path, metavar="SESSION",
                    help=f"{what} 的 session 或任務資料夾 (任務資料夾 = 其下所有 session; "
                         f"也可只給相對 {root.name}/ 的名稱, 例如 BANANA 或 BANANA/20261104_152457); "
                         "不給且沒有 --task / --all 時處理最新一個 session")
    ap.add_argument("--task", nargs="+", default=[], metavar="TASK",
                    help=f"處理 {root.name}/<TASK>/ 下所有 session (可給多個)")
    ap.add_argument("--all", action="store_true", help=f"處理 {root.name}/ 下所有 session")
    ap.add_argument("--list", action="store_true", help="只列出選到的 session, 不處理")
    ap.add_argument("--stop-on-error", action="store_true", help="多個 session 時, 有一個失敗就停止 (預設跳過繼續)")


def resolve_sessions(args, root: Path, marker: str) -> list[Path]:
    """依 add_session_args 的參數決定要處理的 session (去重, 依時間排序)。"""
    def lookup(p: Path) -> Path:
        for cand in (p, root / p):
            if cand.is_dir():
                return cand.resolve()
        sys.exit(f"找不到 {p} (也不在 {root} 下)")

    picked: list[Path] = []
    for t in args.task:
        d = root / t
        if not d.is_dir():
            sys.exit(f"找不到任務資料夾 {d}")
        found = find_sessions(d, marker)
        if not found:
            print(f"[警告] {d} 下沒有 session (找不到 {marker})")
        picked += found
    for p in args.sessions:
        d = lookup(p)
        found = [d] if (d / marker).is_file() else find_sessions(d, marker)
        if not found:
            sys.exit(f"{d} 不是 session, 其下也沒有 session (找不到 {marker})")
        picked += found
    if args.all:
        picked += find_sessions(root, marker)
    if not (args.task or args.sessions or args.all):
        picked = [latest_session(root, marker)]
    uniq = list(dict.fromkeys(p.resolve() for p in picked))
    return sorted(uniq, key=lambda p: (p.name, str(p)))


def run_sessions(sessions: list[Path], root: Path, fn, list_only: bool = False, stop_on_error: bool = False) -> None:
    """逐一執行 fn(session); 多個 session 時單一失敗 (SystemExit / 例外) 只記錄並跳過, 最後印出摘要。"""
    n = len(sessions)
    if list_only or n > 1:
        print(f"共 {n} 個 session:")
        for s in sessions:
            print(f"  {session_rel(s, root)}")
    if list_only:
        return
    if n == 1:
        fn(sessions[0])
        return
    failed, done = [], 0
    for i, s in enumerate(sessions, 1):
        name = session_rel(s, root)
        print(f"\n===== [{i}/{n}] {name} =====")
        try:
            fn(s)
        except KeyboardInterrupt:
            raise
        except (SystemExit, Exception) as e:  # noqa: BLE001
            msg = e.code if isinstance(e, SystemExit) else f"{type(e).__name__}: {e}"
            if isinstance(e, SystemExit) and msg in (None, 0):
                done += 1
                continue
            print(f"[失敗] {name}: {msg}")
            failed.append((name, msg))
            if stop_on_error:
                break
        else:
            done += 1
    print(f"\n===== 完成: {done}/{n} 成功" + (f", {len(failed)} 失敗" if failed else "") + " =====")
    for name, msg in failed:
        print(f"  失敗 {name}: {msg}")
    if failed:
        sys.exit(1)
