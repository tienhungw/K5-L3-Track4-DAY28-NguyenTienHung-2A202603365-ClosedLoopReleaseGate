"""Bộ kịch bản khắc nghiệt TỰ SINH dùng để thiết kế/tinh chỉnh `safe_policy_action` (không dùng dữ liệu MSHV).

Chạy (từ thư mục gốc repo):  python stretch/policy_stress_suite.py
7 nhóm × 40 kịch bản: thường, đường ướt (brake_eff 0.5–0.8), trễ + nhiễu cao, rớt khung cảm biến,
người dừng đột ngột, hành lang dài (x_goal 15–19 m), tổ hợp tất cả. Điểm phân bậc dùng đúng công thức của evaluate.py.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
from lib import sim
from starter import release_gate as rg

def suites(seed=123, n=40):
    rng = np.random.default_rng(seed)
    def base(i):
        return {"v_init": float(rng.uniform(1.45, 2.0)), "t_cut": float(rng.uniform(1.5, 4.0)),
                "gap_cut": float(rng.uniform(1.3, 3.5)), "v_lead": float(rng.uniform(0.0, 0.6)),
                "gap_rear": float(rng.uniform(1.8, 2.6)), "seed": int(rng.integers(0, 10**6))}
    out = {}
    out["plain"] = [base(i) for i in range(n)]
    out["wet"] = [{**base(i), "road_wet": True, "brake_eff": float(rng.uniform(0.5, 0.8))} for i in range(n)]
    out["delay_noise"] = [{**base(i), "base_delay_s": float(rng.uniform(0.15, 0.35)), "sensor_noise_std": float(rng.uniform(0.05, 0.25))} for i in range(n)]
    out["drop"] = [{**base(i), "frame_drop_p": float(rng.uniform(0.2, 0.6)), "sensor_noise_std": 0.08} for i in range(n)]
    out["sudden"] = [{**(b := base(i)), "v_lead": float(rng.uniform(0.3, 0.7)), "sudden_stop_t": b["t_cut"] + float(rng.uniform(0.2, 1.5))} for i in range(n)]
    out["long"] = [{**base(i), "x_goal": float(rng.uniform(15.0, 19.0)), "cross_duration": float(rng.uniform(1.5, 3.5))} for i in range(n)]
    out["combo"] = [{**(b := base(i)), "road_wet": True, "brake_eff": float(rng.uniform(0.55, 0.85)), "base_delay_s": float(rng.uniform(0.1, 0.3)),
                     "sensor_noise_std": float(rng.uniform(0.0, 0.2)), "frame_drop_p": float(rng.uniform(0.0, 0.4)),
                     "sudden_stop_t": b["t_cut"] + float(rng.uniform(0.3, 1.5)), "x_goal": float(rng.uniform(12.5, 17.0))} for i in range(n)]
    return out

def score(policy, scs):
    sc, cr, nm, hb = [], 0, 0, 0
    for s in scs:
        ep = sim.run_custom_policy_episode(policy, s)
        nm += ep["near_misses"]; hb += ep["hard_brakes"]
        if ep["collided"]:
            cr += 1; sc.append(0.0)
        else:
            sc.append(ep["progress"] * 0.8 ** ep["near_misses"] * 0.9 ** ep["hard_brakes"])
    m = float(np.mean(sc)); c = cr / len(scs)
    frac = float(np.clip((m - 0.45) / 0.53 - 0.5 * c, 0, 1))
    return m, c, frac, nm, hb

def run(policy, label=""):
    fr = []
    for name, scs in suites().items():
        m, c, f, nm, hb = score(policy, scs)
        fr.append(f)
        print(f"  {name:12s} score={m:.3f} crash={c*100:4.1f}% frac={f*100:5.1f}% nm={nm} hb={hb}")
    print(f"{label} MEAN frac={np.mean(fr)*100:.1f}%")
    return float(np.mean(fr))

if __name__ == "__main__":
    run(rg.safe_policy_action, "student")
    run(lambda o: o["base_perc_cmd"], "PercMLP raw")
