import json
import math
import os

MEANS = [4.727516, 4.750243, 4.767969, 8.060291, 4.968955, 0.043121, 0.169908, 0.010281, 0.015292, 0.015986, 0.052467, 13.89871, 2.557692, 0.867821, 3.651685, 1.002571, 11.446993, 0.165161, 9.185245, 1.00637, -0.021016, -0.038067, 0.396416, 4.527256, 0.322514]
STDS = [1.571009, 1.56017, 1.549517, 1.31499, 1.41451, 0.576475, 0.605846, 0.296894, 0.151009, 0.100175, 0.029847, 7.748136, 0.557381, 0.8429, 1.480906, 0.384815, 0.071476, 0.371326, 1.389332, 0.201926, 0.237925, 0.429676, 0.349632, 1.598756, 0.271282]
W_LOG = [0.183194, 0.157335, 0.136077, 0.010836, 0.116956, -0.152661, 0.123843, -0.188185, -0.123203, 0.326564, 0.197012, 0.040242, 0.135125, 0.039758, -0.094993, -0.383222, 0.14746, -0.081553, 0.236615, 0.452965, 0.186885, 0.190009, 0.107454, 0.121945, 0.038759]
B_LOG = -2.433727
W_REG = [0.13277, 0.122121, 0.095984, 0.173796, 0.144634, -0.132408, -0.07234, -0.14769, -0.33078, 0.312339, -0.004458, 0.005438, 0.040861, -0.004685, 0.058304, -0.227656, -0.021292, -0.017268, 0.570732, 0.082148, 0.107344, 0.164233, 0.050428, 0.110525, 0.035573]
B_REG = 9.049839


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
    spike_ratio = math.log1p(mx / max(1.0, d_last3))
    rem_needed = math.log1p(max(0, 100000 - v))
    is_new = 1.0 if days <= 7 else 0.0
    proj_log = math.log1p(v + 30.0 * d_last3 * math.exp(max(-0.5, min(1.5, slope7 * 7.0))))
    last_vs_3 = math.log((d_last + 5.0) / (d_last3 + 5.0))
    last_vs_7 = math.log((d_last + 5.0) / (d_last7 + 5.0))

    recent_share = sum(dv[-min(7, n):]) / max(1, v)
    v_per_day = math.log1p(v / max(1, days))

    lys = [math.log1p(x) for x in dv]
    ly_m = sum(lys) / n
    ly_std = math.sqrt(sum((y - ly_m) ** 2 for y in lys) / n)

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
        math.log1p(days),
        spike_ratio,
        rem_needed,
        is_new,
        proj_log,
        med_ratio,
        last_vs_3,
        last_vs_7,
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
