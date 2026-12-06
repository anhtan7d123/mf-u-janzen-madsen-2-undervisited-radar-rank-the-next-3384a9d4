import json
import math
import os

MEANS = [4.727516, 4.750243, 4.767969, 8.060291, 4.968955, 0.043121, 0.169908, 0.010281, 0.015292, 0.015986, 0.052467, 13.898710, 2.557692, 0.867821, 0.144649, 0.002886, 3.651685, 1.002571, 0.495054, 0.587843, 11.446993, 0.165161, 9.185245, 1.006370, -0.021016, -0.038067, 0.027818, 0.396416, 4.527256, 0.322514]
STDS = [1.571009, 1.560170, 1.549517, 1.314990, 1.414510, 0.576475, 0.605846, 0.296894, 0.151009, 0.100175, 0.029847, 7.748136, 0.557381, 0.842900, 0.100567, 0.026353, 1.480906, 0.384815, 0.499976, 0.337454, 0.071476, 0.371326, 1.389332, 0.201926, 0.237925, 0.429676, 0.473132, 0.349632, 1.598756, 0.271282]
W_LOG = [0.139032, 0.117175, 0.103932, 0.031529, 0.093581, -0.109656, 0.080246, -0.106671, -0.075865, 0.226535, 0.109226, 0.031076, 0.094310, 0.008739, 0.087349, -0.013020, -0.066477, -0.214184, -0.165014, 0.102504, 0.110792, -0.066097, 0.180393, 0.339796, 0.156844, 0.142285, -0.120971, 0.083379, 0.100738, 0.084534]
B_LOG = -3.505689
W_REG = [0.476107, 0.448167, 0.397088, -0.082330, -0.036528, -0.173160, -0.066126, -0.224651, -0.523111, 0.460195, 0.047030, -0.002435, 0.080112, -0.023345, 0.035958, 0.015645, -0.153092, -0.315230, 0.016117, 0.081001, 0.019074, -0.217743, 0.328587, 0.118237, 0.279137, 0.364524, -0.235905, 0.031143, 0.008556, 0.023185]
B_REG = 8.009470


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
    fav = g["favorites"]
    fav_rate = fav / max(1, v)
    sess = g["avg_session_min"]
    days = g.get("days_since_release", n)

    d_last = dv[-1]
    d_prev = dv[-2] if n >= 2 else d_last
    d_last3 = sum(dv[-min(3, n):]) / min(3, n)
    d_last7 = sum(dv[-min(7, n):]) / min(7, n)
    if n > 3:
        prev_slice = dv[-min(6, n):-3]
        d_prev3 = sum(prev_slice) / len(prev_slice)
        accel = math.log((d_last3 + 10.0) / (d_prev3 + 10.0))
    else:
        accel = 0.0

    if n > 7:
        prev7 = dv[-min(14, n):-7]
        d_prev7 = sum(prev7) / len(prev7)
        accel7 = math.log((d_last7 + 10.0) / (d_prev7 + 10.0))
    else:
        accel7 = 0.0

    slope3 = calc_slope(dv[-min(3, n):])
    slope7 = calc_slope(dv[-min(7, n):])
    slope_all = calc_slope(dv)

    mx = max(dv)
    mx_idx = max(i for i, val in enumerate(dv) if val == mx)
    is_fading_spike = 1.0 if (mx_idx < n - 1 and d_last < 0.7 * mx) else 0.0
    spike_ratio = math.log1p(mx / max(1.0, d_last3))
    peak_recency = (mx_idx + 1) / max(1, n)

    rem_needed = math.log1p(max(0, 100000 - v))
    is_new = 1.0 if days <= 7 else 0.0
    proj_log = math.log1p(v + 30.0 * d_last3 * math.exp(max(-0.5, min(1.5, slope7 * 7.0))))
    last_vs_3 = math.log((d_last + 5.0) / (d_last3 + 5.0))
    last_vs_7 = math.log((d_last + 5.0) / (d_last7 + 5.0))
    last_vs_prev = math.log((d_last + 5.0) / (d_prev + 5.0))

    recent_share = sum(dv[-min(7, n):]) / max(1, v)
    v_per_day = math.log1p(v / max(1, days))

    lys = [math.log1p(x) for x in dv]
    ly_m = sum(lys) / n
    ly_std = math.sqrt(sum((y - ly_m) ** 2 for y in lys) / n)

    staying = fav_rate * math.log1p(sess)
    momentum_stay = slope7 * staying

    return [
        math.log1p(d_last),
        math.log1p(d_last3),
        math.log1p(d_last7),
        math.log1p(v),
        math.log1p(fav),
        accel,
        accel7,
        slope3,
        slope7,
        slope_all,
        fav_rate,
        sess,
        math.log1p(sess),
        fav_rate * sess,
        staying,
        momentum_stay,
        math.log1p(days),
        spike_ratio,
        is_fading_spike,
        peak_recency,
        rem_needed,
        is_new,
        proj_log,
        med_ratio,
        last_vs_3,
        last_vs_7,
        last_vs_prev,
        recent_share,
        v_per_day,
        ly_std,
    ]


def score_game(g, med_ratio=1.0):
    x = features(g, med_ratio)
    xs = [(x[j] - MEANS[j]) / STDS[j] for j in range(len(MEANS))]
    s_log = B_LOG + sum(W_LOG[j] * xs[j] for j in range(len(W_LOG)))
    s_reg = B_REG + sum(W_REG[j] * xs[j] for j in range(len(W_REG)))
    return 0.3 * s_log + 0.7 * s_reg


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
