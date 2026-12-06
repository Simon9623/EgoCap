"""results/metrics.json -> results/report.md (各 session 的平均, 以及每個指標在各 session 的排名)。只用標準庫 + numpy。"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
COLS = [("coverage", "覆蓋", "{:.0%}"), ("jitter_mm", "抖動 mm", "{:.2f}"), ("jitter_deg", "抖動 °", "{:.3f}"),
        ("sift_px@0.5s", "SIFT px 0.5s", "{:.3f}"), ("sift_px@2s", "SIFT px 2s", "{:.3f}"),
        ("sift_px@5s", "SIFT px 5s", "{:.3f}"), ("sift_px@15s", "SIFT px 15s", "{:.3f}"),
        ("depth_cm@0.5s", "深度 cm 0.5s", "{:.3f}"), ("depth_cm@5s", "深度 cm 5s", "{:.3f}"),
        ("depth_cm@15s", "深度 cm 15s", "{:.3f}"), ("depth_in@15s", "深度內點 15s", "{:.1%}"),
        ("ate_vs_orb_cm", "與ORB差 cm", "{:.2f}"), ("backend_s", "後端 s", "{:.1f}")]
ORDER = ["orb_raw", "orb_final", "graph_full", "graph_full_smooth", "graph_no_depth", "graph_no_revisit",
         "graph_no_smooth", "graph_no_cull", "graph_no_mask", "graph_all_obs", "graph_seed_only"]


def main():
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "results" / "metrics.json"
    data = json.loads(src.read_text())
    sessions = [s for s in data if data[s]]
    methods = [m for m in ORDER if all(m in data[s]["methods"] for s in sessions)]
    lines = [f"# graph SLAM 消融結果 ({len(sessions)} 個 session 平均)", "",
             "| 方法 | " + " | ".join(c[1] for c in COLS) + " |", "|---" * (len(COLS) + 1) + "|"]
    for m in methods:
        row = []
        for key, _, fmt in COLS:
            v = [data[s]["methods"][m].get(key, np.nan) for s in sessions]
            v = [x for x in v if x is not None and np.isfinite(x)]
            row.append(fmt.format(np.mean(v)) if v else "-")
        lines.append(f"| {m} | " + " | ".join(row) + " |")
    # 每個 session: graph_full 相對 orb_raw 在 SIFT / 深度指標上的勝負
    lines += ["", "## graph_full vs orb_raw (各 session, 越小越好)", "",
              "| session | " + " | ".join(k for k, _, _ in COLS[3:10]) + " |", "|---" * 8 + "|"]
    for s in sessions:
        g, o = data[s]["methods"].get("graph_full", {}), data[s]["methods"].get("orb_raw", {})
        lines.append(f"| {s} | " + " | ".join(f"{g.get(k, np.nan):.3f} / {o.get(k, np.nan):.3f}"
                                              for k, _, _ in COLS[3:10]) + " |")
    lines += ["", "影像對數: " + "; ".join(f"{s}: {data[s]['pairs']}" for s in sessions)]
    out = src.with_name("report.md")
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
