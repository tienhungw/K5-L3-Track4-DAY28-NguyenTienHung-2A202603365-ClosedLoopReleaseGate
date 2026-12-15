"""ST1 · So sánh khoảng tin cậy 95 %: Wilson, bootstrap theo lượt (episode) và bootstrap theo cụm cảnh.

Chạy (từ thư mục gốc repo):
    python stretch/cluster_bootstrap.py [--data data/my_data] [--out stretch/st1_result.json]

Dữ liệu: 60 kịch bản trong `scenarios.npz`, đã gán sẵn 15 cụm cảnh (`cluster_id`, 4 kịch bản/cụm).
Với mỗi cấu hình (v1, v2_monolith, v2_staged_patch) ta chạy lại đúng các lượt vòng kín như CP4, rồi so sánh:
    - Wilson 95 %                 (giả định 60 lượt độc lập)
    - Episode bootstrap 95 %      (lấy mẫu lại có hoàn lại từng lượt, cũng giả định độc lập)
    - Scene-cluster bootstrap 95 % (lấy mẫu lại có hoàn lại cả cụm cảnh, hàm `scene_cluster_bootstrap_ci` ở CP4)
Ngoài ra đo hệ số tương quan nội cụm (ICC, ước lượng ANOVA một chiều) và "design effect"
`DEFF = 1 + (m - 1) * ICC` để giải thích vì sao khoảng theo cụm rộng hơn (hoặc không).
Cuối cùng chạy một thí nghiệm Monte Carlo có kiểm soát: dữ liệu sinh với ICC biết trước, đo tỷ lệ phủ
(coverage) thực tế của mỗi loại khoảng tin cậy so với mức danh nghĩa 95 %.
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
from lib.io import load_pack  # noqa: E402
from starter.diagnosis import scene_cluster_bootstrap_ci, wilson_interval  # noqa: E402


def episode_bootstrap_ci(ep_success: np.ndarray, n_boot: int = 2000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float]:
    """Bootstrap ngây thơ: lấy mẫu lại có hoàn lại từng lượt (bỏ qua cấu trúc cụm)."""
    x = np.asarray(ep_success, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    rates = x[idx].mean(axis=1)
    return float(np.percentile(rates, 100 * alpha / 2)), float(np.percentile(rates, 100 * (1 - alpha / 2)))


def icc_anova(y: np.ndarray, cluster_ids: np.ndarray) -> float:
    """Hệ số tương quan nội cụm ICC(1) theo ANOVA một chiều (cụm cân bằng hoặc gần cân bằng)."""
    y = np.asarray(y, dtype=float)
    uniq = np.unique(cluster_ids)
    k = len(uniq)
    n = len(y)
    groups = [y[cluster_ids == c] for c in uniq]
    m0 = (n - sum(len(g) ** 2 for g in groups) / n) / (k - 1)
    grand = y.mean()
    msb = sum(len(g) * (g.mean() - grand) ** 2 for g in groups) / (k - 1)
    msw = sum(((g - g.mean()) ** 2).sum() for g in groups) / max(n - k, 1)
    denom = msb + (m0 - 1) * msw
    return float((msb - msw) / denom) if denom > 1e-12 else 0.0


def pass_vectors(pack) -> dict[str, np.ndarray]:
    S = pack.scenarios
    sc = [{"v_init": float(S["v_init"][i]), "t_cut": float(S["t_cut"][i]), "gap_cut": float(S["gap_cut"][i]),
           "v_lead": float(S["v_lead"][i]), "gap_rear": float(S["gap_rear"][i])} for i in range(len(S["v_init"]))]
    cfgs = {
        "v1 (det-v1 + SafeRule)": ("SafeRule", "v1_delay", "v1_missed"),
        "v2_monolith (det-v2 + PercMLP)": ("PercMLP", "v2_delay", "v2_missed"),
        "v2_staged_patch (det-v2 vá + PercMLP_plus)": ("PercMLP_plus", "v2_patched_delay", "v2_patched_missed"),
    }
    out = {}
    for name, (pl, dk, mk) in cfgs.items():
        out[name] = np.array([
            sim.run_episode(pl, sc[i], det_detect_delay_s=float(S[dk][i]), det_missed=bool(S[mk][i]))["success"]
            for i in range(len(sc))
        ], dtype=float)
    return out


def coverage_experiment(n_clusters: int = 15, m: int = 4, p: float = 0.8, icc: float = 0.5,
                        n_rep: int = 300, seed: int = 2026) -> dict:
    """Monte Carlo: sinh dữ liệu Beta-Bernoulli có ICC biết trước, đo tỷ lệ phủ thật của từng loại CI."""
    rng = np.random.default_rng(seed)
    # Beta(a, b) với mean p và ICC = 1 / (a + b + 1)
    s = (1.0 / icc - 1.0) if icc > 0 else None  # ICC = 0: mọi cụm cùng xác suất p (độc lập hoàn toàn)
    hits = {"wilson": 0, "episode_bootstrap": 0, "cluster_bootstrap": 0}
    widths = {k: [] for k in hits}
    cids = np.repeat(np.arange(n_clusters), m)
    for r in range(n_rep):
        pc = rng.beta(p * s, (1 - p) * s, size=n_clusters) if s is not None else np.full(n_clusters, p)
        y = (rng.random(n_clusters * m) < np.repeat(pc, m)).astype(float)
        cis = {
            "wilson": wilson_interval(int(y.sum()), len(y)),
            "episode_bootstrap": episode_bootstrap_ci(y, n_boot=400, seed=r),
            "cluster_bootstrap": scene_cluster_bootstrap_ci(y, cids, n_boot=400, seed=r),
        }
        for k, (lo, hi) in cis.items():
            hits[k] += int(lo <= p <= hi)
            widths[k].append(hi - lo)
    return {
        "setup": {"n_clusters": n_clusters, "per_cluster": m, "true_p": p, "true_icc": icc, "replications": n_rep},
        "coverage": {k: hits[k] / n_rep for k in hits},
        "mean_width": {k: float(np.mean(v)) for k, v in widths.items()},
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="ST1: Wilson vs episode bootstrap vs scene-cluster bootstrap")
    ap.add_argument("--data", default=str(ROOT / "data" / "my_data"))
    ap.add_argument("--out", default=str(ROOT / "stretch" / "st1_result.json"))
    args = ap.parse_args(argv)

    pack = load_pack(Path(args.data))
    cids = np.asarray(pack.scenarios["cluster_id"])
    rows = {}
    for name, y in pass_vectors(pack).items():
        w = wilson_interval(int(y.sum()), len(y))
        e = episode_bootstrap_ci(y, n_boot=2000, seed=13)
        c = scene_cluster_bootstrap_ci(y, cids, n_boot=2000, seed=13)
        icc = icc_anova(y, cids)
        m = len(y) / len(np.unique(cids))
        rows[name] = {
            "success_rate": float(y.mean()),
            "wilson_95": [round(w[0], 4), round(w[1], 4)],
            "episode_bootstrap_95": [round(e[0], 4), round(e[1], 4)],
            "cluster_bootstrap_95": [round(c[0], 4), round(c[1], 4)],
            "width": {"wilson": round(w[1] - w[0], 4), "episode": round(e[1] - e[0], 4), "cluster": round(c[1] - c[0], 4)},
            "icc": round(icc, 4),
            "design_effect": round(1 + (m - 1) * icc, 4),
        }

    exp = {str(icc): coverage_experiment(icc=icc) for icc in (0.0, 0.3, 0.6)}
    out = {"n_scenarios": int(len(cids)), "n_clusters": int(len(np.unique(cids))), "real_data": rows, "coverage_experiment": exp}
    Path(args.out).write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"{'cấu hình':45s} {'p̂':>5s} {'Wilson':>17s} {'Episode BS':>17s} {'Cluster BS':>17s}  ICC   DEFF")
    for name, r in rows.items():
        f = lambda ab: f"[{ab[0]:.3f},{ab[1]:.3f}]"
        print(f"{name:45s} {r['success_rate']:5.3f} {f(r['wilson_95']):>17s} {f(r['episode_bootstrap_95']):>17s} "
              f"{f(r['cluster_bootstrap_95']):>17s}  {r['icc']:+.2f}  {r['design_effect']:.2f}")
    print("\nThí nghiệm phủ (15 cụm × 4 lượt, p = 0.8, 300 lần lặp):")
    for icc, e in exp.items():
        cv, wd = e["coverage"], e["mean_width"]
        print(f"  ICC={icc}: coverage Wilson={cv['wilson']:.2f}, episode={cv['episode_bootstrap']:.2f}, "
              f"cluster={cv['cluster_bootstrap']:.2f} | width W={wd['wilson']:.3f}, E={wd['episode_bootstrap']:.3f}, C={wd['cluster_bootstrap']:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
