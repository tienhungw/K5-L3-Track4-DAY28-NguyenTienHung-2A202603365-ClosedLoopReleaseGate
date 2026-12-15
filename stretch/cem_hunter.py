"""ST2 · Săn kịch bản thất bại hiếm của `PercMLP_plus` bằng Cross-Entropy Method (CEM).

Chạy (từ thư mục gốc repo):
    python stretch/cem_hunter.py [--out stretch/st2_result.json]

Không gian tìm kiếm x = (v_init, gap_cut, extra_delay_s), các tham số khác cố định như lưới CP3
(`t_cut = 2.0`, `v_lead = 0.05`, tác nhân phía sau `reactive`).
"Thất bại" = va chạm HOẶC `min_ttc < 0.4 s` (dùng `starter.scenarios.min_ttc` của CP3).
Hàm mục tiêu cần cực tiểu: `J(x) = 0` nếu va chạm, ngược lại `min_ttc` (cắt trên ở 5 s).

Ngân sách: 120 lượt gọi `lib.sim.run_episode` cho mỗi phương pháp.
    - Monte Carlo (MC): 120 mẫu đều trong hộp tham số.
    - CEM: 6 vòng × 20 mẫu; mỗi vòng giữ 25 % mẫu tốt nhất (elite) để cập nhật phân phối Gauss
      (cắt về hộp), có làm mịn alpha = 0.7 và sàn độ lệch chuẩn để tránh sụp sớm.
So sánh trên 20 seed: số mẫu thất bại tìm được, số lượt gọi tới thất bại ĐẦU TIÊN, và J nhỏ nhất.
Hai dải độ trễ được thử: `0–0.2 s` (dải của lab) và `0–0.8 s` (mở rộng, theo gợi ý docs/STRETCH.md),
mỗi dải trên hai hộp: `gap_cut ∈ [0.6, 3.5]` (gồm cắt ngang cực sát) và `gap_cut ∈ [1.4, 3.5]` (miền lưới CP3, lỗi hiếm).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from lib import sim  # noqa: E402
from starter.scenarios import min_ttc  # noqa: E402

PLANNER = "PercMLP_plus"
TTC_FAIL = 0.4
BUDGET = 120
NAMES = ("v_init", "gap_cut", "extra_delay_s")


def objective(x: np.ndarray) -> tuple[float, bool]:
    v_init, gap_cut, delay = (float(t) for t in x)
    ep = sim.run_episode(PLANNER, {"v_init": v_init, "t_cut": 2.0, "gap_cut": gap_cut, "v_lead": 0.05},
                         follower_mode="reactive", extra_delay_s=delay)
    if ep["collided"]:
        return 0.0, True
    ttc = min_ttc(ep["gaps_m"], ep["ego_speeds"], ep["lead_speeds"])
    j = float(min(ttc, 5.0))
    return j, j < TTC_FAIL


def monte_carlo(lo: np.ndarray, hi: np.ndarray, rng: np.random.Generator) -> list[tuple[np.ndarray, float, bool]]:
    xs = rng.uniform(lo, hi, size=(BUDGET, len(lo)))
    return [(x, *objective(x)) for x in xs]


def cem(lo: np.ndarray, hi: np.ndarray, rng: np.random.Generator, n_iter: int = 6, n_per: int = 20,
        elite_frac: float = 0.25, smooth: float = 0.7) -> list[tuple[np.ndarray, float, bool]]:
    mu = (lo + hi) / 2.0
    sigma = (hi - lo) / 2.0
    sigma_floor = (hi - lo) * 0.03
    hist = []
    n_elite = max(2, int(round(elite_frac * n_per)))
    for _ in range(n_iter):
        xs = np.clip(rng.normal(mu, sigma, size=(n_per, len(lo))), lo, hi)
        batch = [(x, *objective(x)) for x in xs]
        hist.extend(batch)
        elite = np.array([b[0] for b in sorted(batch, key=lambda b: b[1])[:n_elite]])
        mu = smooth * elite.mean(axis=0) + (1 - smooth) * mu
        sigma = np.maximum(smooth * elite.std(axis=0) + (1 - smooth) * sigma, sigma_floor)
    return hist


def summarize(hist: list[tuple[np.ndarray, float, bool]]) -> dict:
    fails = [i for i, h in enumerate(hist) if h[2]]
    best = min(hist, key=lambda h: h[1])
    return {
        "n_evals": len(hist),
        "n_failures": len(fails),
        "first_failure_at": (fails[0] + 1) if fails else None,
        "best_J": float(best[1]),
        "best_x": dict(zip(NAMES, (round(float(v), 3) for v in best[0]))),
    }


def run_range(delay_max: float, seeds: range, gap_min: float = 0.60) -> dict:
    lo = np.array([1.40, gap_min, 0.0])
    hi = np.array([2.00, 3.50, delay_max])
    per = {"mc": [], "cem": []}
    for s in seeds:
        per["mc"].append(summarize(monte_carlo(lo, hi, np.random.default_rng(1000 + s))))
        per["cem"].append(summarize(cem(lo, hi, np.random.default_rng(2000 + s))))
    agg = {}
    for k, rows in per.items():
        firsts = [r["first_failure_at"] if r["first_failure_at"] is not None else BUDGET + 1 for r in rows]
        agg[k] = {
            "mean_failures_found": float(np.mean([r["n_failures"] for r in rows])),
            "mean_first_failure_eval": float(np.mean(firsts)),
            "runs_with_failure": int(sum(r["n_failures"] > 0 for r in rows)),
            "mean_best_J": float(np.mean([r["best_J"] for r in rows])),
            "mean_best_delay_s": float(np.mean([r["best_x"]["extra_delay_s"] for r in rows])),
        }
    return {"box": {"lo": lo.tolist(), "hi": hi.tolist()}, "aggregate": agg, "example_cem_run": per["cem"][0],
            "failure_rate_ratio_cem_over_mc": (agg["cem"]["mean_failures_found"] / agg["mc"]["mean_failures_found"]
                                               if agg["mc"]["mean_failures_found"] > 0 else None)}


def delay_sensitivity() -> dict:
    """Quét 1 chiều: với cùng (v_init, gap_cut) nguy hiểm, trễ thêm có làm min_ttc tụt không?"""
    out = {}
    for d in (0.0, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8):
        j, _ = objective(np.array([2.0, 1.0, d]))
        out[f"{d:.1f}"] = round(j, 3)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="ST2: CEM vs Monte Carlo săn biên va chạm PercMLP_plus")
    ap.add_argument("--out", default=str(ROOT / "stretch" / "st2_result.json"))
    ap.add_argument("--seeds", type=int, default=20)
    args = ap.parse_args(argv)

    res = {
        "planner": PLANNER, "budget_per_method": BUDGET, "fail_definition": f"collided or min_ttc < {TTC_FAIL}s",
        # Hộp rộng (gồm cả cắt ngang cực sát 0.6 m): thất bại không hiếm
        "delay_0_200ms": run_range(0.2, range(args.seeds)),
        "delay_0_800ms": run_range(0.8, range(args.seeds)),
        # Miền vận hành của lưới CP3 (gap_cut >= 1.4 m): PercMLP_plus 0 % va chạm ở trễ <= 0.3 s -> thất bại HIẾM
        "rare_gap_ge_1.4_delay_0_200ms": run_range(0.2, range(args.seeds), gap_min=1.4),
        "rare_gap_ge_1.4_delay_0_800ms": run_range(0.8, range(args.seeds), gap_min=1.4),
        "delay_sensitivity_at_v2.0_gap1.0": delay_sensitivity(),
    }
    Path(args.out).write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    for key in ("delay_0_200ms", "delay_0_800ms", "rare_gap_ge_1.4_delay_0_200ms", "rare_gap_ge_1.4_delay_0_800ms"):
        print(f"== {key} (hộp {res[key]['box']})")
        for m, a in res[key]["aggregate"].items():
            print(f"  {m:3s}: lỗi tìm được TB={a['mean_failures_found']:.1f}/120, lượt tới lỗi đầu TB={a['mean_first_failure_eval']:.1f}, "
                  f"seed có lỗi={a['runs_with_failure']}/{args.seeds}, J nhỏ nhất TB={a['mean_best_J']:.3f}, trễ tại J min TB={a['mean_best_delay_s']:.2f}s")
        print(f"  tỷ lệ số lỗi CEM/MC = {res[key]['failure_rate_ratio_cem_over_mc']}")
        print(f"  ví dụ CEM: {res[key]['example_cem_run']}")
    print("Độ nhạy theo trễ tại v_init=2.0, gap_cut=1.0:", res["delay_sensitivity_at_v2.0_gap1.0"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
