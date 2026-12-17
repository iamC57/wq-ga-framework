"""示範用的 GA search space（範本 + placeholder）:
    Region: USA, delay: 1, decay: 0, neutralization: MARKET
用 src 的 GeneticAlgorithmProcess 演化,把每個跑過的 alpha 依 Sharpe 由高到低輸出成 CSV。

用法:
    python scripts/run_ga_search.py                  # 乾跑,用 FakeWorker(不打 BRAIN API,不耗模擬額度)
    python scripts/run_ga_search.py --live            # 真的打 BRAIN API(會耗用模擬額度、需要生物驗證)
    python scripts/run_ga_search.py --live --generations 3 --population 10   # 縮小規模先試跑

需要先在終端機自己設定(--live 才需要):
    export WQ_BRAIN_USERNAME=...
    export WQ_BRAIN_PASSWORD=...
"""
import argparse
import csv
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.alpha import DB_PATH, AlphaStage, init_db  # noqa: E402
from src.paths import RESULTS_DIR, ensure_dirs  # noqa: E402
from src.research_process import GeneticAlgorithmProcess  # noqa: E402
from src.scorer import CombinedPiecewiseScorer  # noqa: E402
from src.worker import FakeWorker, Worker, run_worker_in_background  # noqa: E402

TEMPLATE = """
data1 = ts_backfill(<field_a>, <backfill_days>);
data2 = ts_backfill(<field_b>, <backfill_days>);
diff = <diff_op>(data1, data2);
alpha = <ts_neut_op>(diff, <ts_neut_days>);
alpha_gp = <group_neut_op>(<group_neut_op>(alpha, <gp1>), <gp2>);
<ts_decay_op>(alpha_gp, <ts_decay_days>)
"""

SPACE = {
    # Illustrative search space: replace FIELD_* with field IDs from your own field search
    # (scripts/fetch_data_fields.py + scripts/find_candidates.py).
    "<field_a>": ["FIELD_A1", "FIELD_A2", "FIELD_A3"],
    "<field_b>": ["FIELD_B1", "FIELD_B2", "FIELD_B3", "FIELD_B4"],
    "<backfill_days>": ["5", "10", "21", "63", "126"],
    "<group_neut_op>": ["group_zscore", "group_rank", "group_neutralize"],
    "<ts_decay_op>": ["ts_mean", "ts_decay_linear"],
    "<ts_neut_op>": ["ts_rank", "ts_zscore", "ts_av_diff", "ts_delta"],
    "<ts_neut_days>": ["5", "10", "21", "63", "126", "252", "512"],
    "<ts_decay_days>": ["1", "5", "10", "21", "42", "63"],
    "<diff_op>": ["subtract", "divide"],
    "<gp1>": ["market", "sector", "industry", "subindustry"],
    "<gp2>": ["market", "sector", "industry", "subindustry"],
}

SETTINGS = {
    "instrumentType": "EQUITY", "region": "USA", "universe": "TOP3000",
    "delay": 1, "decay": 0, "neutralization": "MARKET",
    "truncation": 0.08, "pasteurization": "ON", "unitHandling": "VERIFY",
    "nanHandling": "ON", "language": "FASTEXPR", "visualization": False,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="真的打 BRAIN API;預設用 FakeWorker 乾跑")
    parser.add_argument("--generations", type=int, default=15)
    parser.add_argument("--population", type=int, default=50)
    parser.add_argument("--select-rate", type=float, default=0.5)
    parser.add_argument("--mutation-prob", type=float, default=0.05)
    parser.add_argument("--out", default=str(RESULTS_DIR / "ga_search_results.csv"))
    args = parser.parse_args()

    # 每次執行都是獨立一次搜尋:清掉上次留下的 pending/complete/error 檔案,
    # 避免這次的族群跟上次同名(同 process_name、同 gen/idx)的舊檔案「撞名」,
    # 導致新一輪的 alpha 被誤判成「已經跑過」而直接複用舊結果,沒有真的送出新模擬。
    shutil.rmtree(DB_PATH, ignore_errors=True)
    init_db()
    ensure_dirs()  # 確保 DB/ResearchDB/results/ 存在,不然寫CSV會直接報錯

    worker = Worker(multi_simulation=True) if args.live else FakeWorker(multi_simulation=True)
    run_worker_in_background(worker)

    process = GeneticAlgorithmProcess(
        name="fundvsdebt",
        scorer=CombinedPiecewiseScorer(),  # 2026-08-22 改用複合分數,避免GA選出高換手陷阱(見scorer.py說明)
        alpha_template=TEMPLATE,
        alpha_space=SPACE,
        alpha_settings=SETTINGS,
        ga_config={
            "generation": args.generations,
            "population": args.population,
            "select_rate": args.select_rate,
            "mutation_prob": args.mutation_prob,
        },
    )
    process.run()

    rows = []
    for alpha_list in process._alpha_lists:
        for alpha in alpha_list.get_alphas().values():
            if alpha.stage != AlphaStage.COMPLETE:
                continue
            is_ = alpha.result.get("is", {})
            rows.append({
                "name": alpha.name,
                "expression": alpha.payload.get("regular", "").strip(),
                "sharpe": is_.get("sharpe"),
                "fitness": is_.get("fitness"),
                "turnover": is_.get("turnover"),
            })
    rows.sort(key=lambda r: (r["sharpe"] if r["sharpe"] is not None else -100), reverse=True)

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["name", "expression", "sharpe", "fitness", "turnover"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n共 {len(rows)} 筆完成的 alpha,已依 Sharpe 由高到低寫入 {args.out}")


if __name__ == "__main__":
    main()
