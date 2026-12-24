"""【V5A3】比較多個 run：讀 runs/*/metrics.csv 與 val_final.json，輸出比較表與 loss 曲線。

    python src/compare_runs_v5a3.py runs/v5a3-*                 # 預設寫到 runs/compare_v5a3/

⚠ 只能比同一個資料集的 run；arch 不同時，val_nll 用的哼唱條件也不同（v5a1 = 逐格對齊、v5a2 = 自由），
  跨 arch 請看 val_nll_free、val_nll_aligned，或用 src/eval_v5a3.py 在同一批視窗上比。
"""
import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.generate_v5a3 import setup_plt  # noqa: E402
from src.runlog_v5a3 import CTR  # noqa: E402

NLL = ["val_nll", "val_nll_free", "val_nll_aligned", "val_nll_melody", "val_nll_bass", "val_nll_harm", "val_gain_hum"]
GEN = ["pitch", "onF", "contour", *CTR]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("runs", type=Path, nargs="+")
    p.add_argument("--out", type=Path, default=ROOT / "runs" / "compare_v5a3")
    a = p.parse_args()
    data = []
    for r in a.runs:
        if not (r / "metrics.csv").exists():
            print(f"略過 {r}：沒有 metrics.csv")
            continue
        with open(r / "metrics.csv") as f:
            rows = [{k: float(v) if v else None for k, v in q.items()} for q in csv.DictReader(f)]
        cfg = json.loads((r / "config.json").read_text(encoding="utf-8"))
        fin = json.loads((r / "val_final.json").read_text(encoding="utf-8")) if (r / "val_final.json").exists() else {}
        if rows:
            data.append((r.name, rows, min(rows, key=lambda q: q["val_nll"]), cfg, fin))
    if not data:
        sys.exit("沒有可以比較的 run")
    if len({(c["args"]["dataset"], c["split_hash"]) for *_, c, _ in data}) > 1:
        print("⚠ 這些 run 的資料集或歌曲切分不同，數字不能直接比")
    a.out.mkdir(parents=True, exist_ok=True)

    fmt = lambda v: "" if v is None else f"{v:.3f}"
    lines = ["| run | 最佳 epoch | " + " | ".join(NLL) + " | " + " | ".join(f"{g}（生成）" for g in GEN) + " |",
             "|" + "---|" * (2 + len(NLL) + len(GEN))]
    for name, _, best, cfg, fin in data:
        gen = fin.get(cfg["args"]["hum_timing"], {}).get("gen", {})
        lines.append(f"| {name} | {int(best['epoch'])} | " + " | ".join(fmt(best[k]) for k in NLL) + " | "
                     + " | ".join(fmt(gen.get(k)) for k in GEN) + " |")
    (a.out / "table.md").write_text("\n".join(lines) + "\n\n生成指標來自 val_final.json（訓練完才有），哼唱條件和該 run 的訓練相同。\n", encoding="utf-8")
    print("\n".join(lines))

    plt = setup_plt()
    fig, ax = plt.subplots(1, 4, figsize=(19, 4.2))
    for i, (name, rows, *_) in enumerate(data):
        c, ep = plt.cm.tab10(i % 10), [q["epoch"] for q in rows]
        ax[0].plot(ep, [q["val_nll"] for q in rows], color=c, label=name)
        ax[0].plot(ep, [q["train_ce"] for q in rows], color=c, ls=":", lw=1)
        for k, key in enumerate(("val_nll_melody", "val_nll_bass", "val_nll_harm"), 1):
            ax[k].plot(ep, [q[key] for q in rows], color=c)
    for x, t in zip(ax, ("總 NLL（實線驗證、點線訓練）", "旋律 NLL", "低音 NLL", "和聲 NLL")):
        x.set_title(t)
        x.set_xlabel("epoch")
    ax[0].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(a.out / "curves.png")
    print(f"\n表與曲線在 {a.out}/")


if __name__ == "__main__":
    main()
