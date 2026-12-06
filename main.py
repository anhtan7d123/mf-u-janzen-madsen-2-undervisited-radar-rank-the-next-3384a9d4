import json
import math
import os

MEANS = [4.727516, 4.750243, 8.060291, 0.043121, 0.015292, 0.015986, 0.052467, 13.89871, 3.651685, 1.002571, 11.446993, 0.165161, 9.185245, 1.00637, -0.021016]
STDS = [1.571009, 1.56017, 1.31499, 0.576475, 0.151009, 0.100175, 0.029847, 7.748136, 1.480906, 0.384815, 0.071476, 0.371326, 1.389332, 0.201926, 0.237925]
WR = [0.123211, 0.120458, 0.280114, -0.129625, -0.406435, 0.276442, 0.048466, 0.04501, -0.081933, -0.315387, -0.008148, -0.061076, 0.805124, 0.077331, 0.076905]
BR = 9.049839


def get_active_dv(g):
    dv = g["daily_visits"]
    d = g.get("days_since_release", len(dv))
    if d < len(dv):
        return dv[-d:]
    return dv


def calc_slope(arr):
    m = len(arr)
    if m <= 1:
        return 0.0
    ys = [math.log1p(x) for x in arr]
    xm = (m - 1) / 2.0
    ym = sum(ys) / m
    den = sum((i - xm) ** 2 for i in range(m))
    return sum((i - xm) * (y - ym) for i, y in enumerate(ys)) / den if den > 0 else 0.0


def features(g, med_ratio=1.0):
    dv = get_active_dv(g)
    n = len(dv)
    v = g["visits"]
    fav_rate = g["favorites"] / max(1, v)
    sess = g["avg_session_min"]
    days = g.get("days_since_release", n)

    d_last = dv[-1]
    d_last3 = sum(dv[-min(3, n):]) / min(3, n)
    if n > 3:
        prev_slice = dv[-min(6, n):-3]
        d_prev3 = sum(prev_slice) / len(prev_slice)
        accel = math.log((d_last3 + 10.0) / (d_prev3 + 10.0))
    else:
        accel = 0.0

    slope7 = calc_slope(dv[-min(7, n):])
    slope_all = calc_slope(dv)

    mx = max(dv)
    spike_ratio = math.log1p(mx / max(1.0, d_last3))
    rem_needed = math.log1p(max(0, 100000 - v))
    is_new = 1.0 if days <= 7 else 0.0
    proj_log = math.log1p(v + 30.0 * d_last3 * math.exp(max(-0.5, min(1.5, slope7 * 7.0))))
    last_vs_3 = math.log((d_last + 5.0) / (d_last3 + 5.0))

    return [
        math.log1p(d_last),
        math.log1p(d_last3),
        math.log1p(v),
        accel,
        slope7,
        slope_all,
        fav_rate,
        sess,
        math.log1p(days),
        spike_ratio,
        rem_needed,
        is_new,
        proj_log,
        med_ratio,
        last_vs_3,
    ]


def score_game(g, med_ratio=1.0):
    x = features(g, med_ratio)
    xs = [(x[j] - MEANS[j]) / STDS[j] for j in range(len(WR))]
    return BR + sum(WR[j] * xs[j] for j in range(len(WR)))


def solve(data):
    games = data["games"]
    elig = [g for g in games if g["visits"] < 25000]
    if not elig:
        return []

    non_elig = [g for g in games if g["visits"] >= 25000]
    limit = 10
    med_ratio = 1.0
    if non_elig:
        ratios = []
        for g in non_elig:
            dv = g["daily_visits"]
            k = min(4, len(dv) // 2)
            first = sum(dv[:k])
            last = sum(dv[-k:])
            if first > 0:
                ratios.append(last / first)
        if ratios:
            ratios.sort()
            med_ratio = ratios[len(ratios) // 2]
            if med_ratio < 0.83:
                return []
            if med_ratio < 0.98:
                limit = 3
            elif med_ratio < 1.15:
                limit = 6

    scored = sorted(elig, key=lambda g: (-score_game(g, med_ratio), g["id"]))
    return [g["id"] for g in scored[:limit]]


def main():
    in_files = sorted(os.listdir("/input"))
    os.makedirs("/output", exist_ok=True)
    for fname in in_files:
        if not fname.endswith(".in"):
            continue
        cid = fname[:-3]
        with open(f"/input/{fname}", "r", encoding="utf-8") as f:
            data = json.load(f)
        ranked = solve(data)
        with open(f"/output/{cid}.out", "w", encoding="utf-8") as f:
            json.dump({"ranked": ranked}, f, separators=(",", ":"))


if __name__ == "__main__":
    main()
