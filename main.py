import json
import math
import os

MEANS = [4.727516, 4.750243, 4.767969, 8.060291, 4.968955, 0.043121, 0.169908, 0.010281, 0.015292, 0.015986, 0.052467, 13.898710, 2.557692, 0.867821, 0.144649, 0.002886, 3.651685, 1.002571, 0.495054, 0.587843, 11.446993, -3.115738, 0.165161, 9.185245, 1.006370, -0.021016, -0.038067, 0.027818, 0.396416, 4.527256, 0.322514, 0.690262]
STDS = [1.571009, 1.560170, 1.549517, 1.314990, 1.414510, 0.576475, 0.605846, 0.296894, 0.151009, 0.100175, 0.029847, 7.748136, 0.557381, 0.842900, 0.100567, 0.026353, 1.480906, 0.384815, 0.499976, 0.337454, 0.071476, 1.372646, 0.371326, 1.389332, 0.201926, 0.237925, 0.429676, 0.473132, 0.349632, 1.598756, 0.271282, 0.549748]
W_LOG = [0.156386, 0.119093, 0.094975, 0.020105, 0.111644, -0.181797, 0.093592, -0.202438, -0.174313, 0.349115, 0.086003, 0.030838, 0.158218, -0.090510, 0.050502, -0.078850, -0.060970, -0.361221, -0.207524, 0.127935, 0.187243, 0.168571, -0.098410, 0.260760, 0.475129, 0.268311, 0.249656, -0.205130, 0.058883, 0.105796, 0.136872, 0.227365]
B_LOG = -4.181256
W_REG = [0.144067, 0.127577, 0.069804, 0.118950, 0.080588, -0.163481, -0.071459, -0.203557, -0.450193, 0.297552, -0.032517, -0.004384, 0.045674, -0.024917, -0.016702, 0.015646, 0.059778, -0.149921, 0.008334, 0.044387, -0.033771, -0.126517, -0.021348, 0.794990, 0.069218, 0.199341, 0.349164, -0.187316, 0.017493, 0.103748, 0.051510, 0.105039]
B_REG = 9.049839

GBDT_MODEL = {"base":-3.1933,"lr":0.1,"trees":[[0,6.5309,[15,0.0276,[-0.7287],[0.9341]],[17,0.9516,[3.3786],[-0.3399]]],[0,6.0958,[31,1.4494,[-0.7589],[0.4515]],[17,0.8913,[2.5861],[-0.3274]]],[23,10.1338,[31,1.0858,[-0.8428],[0.1988]],[18,0.5,[2.194],[-0.5751]]],[23,9.9627,[31,1.4494,[-0.8066],[0.1548]],[17,0.8913,[1.7337],[-0.4848]]],[15,0.0178,[21,-1.5714,[-0.7021],[0.3997]],[17,0.9516,[2.062],[-0.3715]]],[5,0.2691,[31,1.0858,[-0.7295],[0.3939]],[1,5.5386,[-0.3215],[1.7821]]],[9,0.1065,[31,0.9605,[-0.7557],[0.2112]],[0,5.5013,[-0.4572],[1.5054]]],[23,9.9627,[31,1.4494,[-0.7495],[0.1301]],[17,0.8913,[1.1295],[-0.5055]]],[31,0.7492,[23,11.0089,[-0.7637],[0.2616]],[17,0.9178,[1.2165],[-0.6333]]],[5,0.2691,[31,1.0858,[-0.6746],[0.2456]],[5,1.4663,[1.2007],[-0.4271]]],[0,6.5309,[15,0.0276,[-0.5895],[0.4207]],[13,0.37,[-0.3267],[1.2356]]],[31,0.6755,[9,0.2038,[-0.7005],[0.2355]],[17,0.9178,[0.8926],[-0.639]]],[9,0.1065,[31,0.9605,[-0.6746],[0.0523]],[13,0.37,[-0.3016],[0.9887]]],[0,5.5013,[30,0.1102,[0.1174],[-0.6581]],[24,1.0276,[-0.1815],[0.8492]]],[9,0.1623,[31,1.0858,[-0.605],[0.2777]],[19,0.9231,[-0.2726],[1.1801]]],[0,6.5309,[31,0.7492,[-0.6807],[0.0259]],[21,-0.8732,[0.9197],[-0.2943]]],[24,1.1735,[0,6.0958,[-0.7157],[0.0487]],[16,4.0943,[0.7597],[-0.4744]]],[31,0.6755,[9,0.2038,[-0.6285],[0.1495]],[17,0.9178,[0.6258],[-0.624]]],[6,0.9767,[1,6.2338,[-0.5308],[0.1521]],[17,0.8913,[1.257],[-0.3579]]],[16,4.0943,[6,0.9767,[-0.0842],[0.9489]],[-0.7086]],[31,0.6755,[23,11.0089,[-0.6326],[0.0252]],[17,0.9178,[0.5399],[-0.5959]]],[24,1.1735,[5,0.2691,[-0.5655],[0.1901]],[29,3.9946,[-0.4479],[0.5991]]],[16,4.0943,[6,0.9767,[-0.0864],[0.8002]],[-0.681]],[31,0.6755,[9,0.2038,[-0.5728],[0.0896]],[17,0.9178,[0.4685],[-0.5768]]],[1,5.1985,[27,-0.3926,[0.0701],[-0.5876]],[17,0.8913,[0.3984],[-0.4955]]],[24,1.1735,[6,0.5509,[-0.5311],[0.1975]],[13,0.8336,[-0.1355],[0.6319]]],[16,4.0943,[6,0.9767,[-0.0924],[0.6861]],[-0.6461]],[17,0.9178,[6,0.9767,[-0.0912],[0.7488]],[9,0.2038,[-0.6423],[-0.0248]]],[31,0.6755,[4,6.452,[-0.5133],[0.1792]],[17,0.9178,[0.3819],[-0.5329]]],[0,6.5309,[11,16.3,[-0.5358],[0.0532]],[21,-0.8732,[0.5531],[-0.3211]]],[16,4.0943,[9,-0.0141,[-0.496],[0.2848]],[-0.6136]],[24,1.1735,[6,0.5509,[-0.4931],[0.1804]],[29,3.9946,[-0.4099],[0.4075]]],[31,0.6755,[4,6.452,[-0.4877],[0.182]],[17,0.9178,[0.3181],[-0.5099]]],[16,4.0943,[9,-0.0141,[-0.4707],[0.2417]],[-0.5894]],[1,5.1985,[30,0.1702,[-0.0058],[-0.5746]],[17,0.8913,[0.2616],[-0.4354]]],[6,0.9767,[11,17.9,[-0.3954],[0.1295]],[27,-0.121,[-0.3714],[0.6491]]],[24,1.0276,[5,0.3734,[-0.5075],[0.2162]],[27,-0.121,[-0.4219],[0.3416]]],[31,0.6755,[4,6.452,[-0.4623],[0.1855]],[17,0.9178,[0.2612],[-0.4753]]],[16,4.0943,[6,0.9767,[-0.0992],[0.4624]],[-0.5554]],[0,6.5309,[11,16.3,[-0.4844],[0.0326]],[21,-0.8732,[0.4235],[-0.3132]]],[16,4.0943,[9,-0.0141,[-0.4286],[0.1878]],[-0.5364]],[1,5.1985,[19,0.7273,[0.0157],[-0.5832]],[11,17.9,[-0.1162],[0.4024]]],[17,0.9516,[6,0.9767,[-0.1189],[0.4988]],[-0.5287]],[31,0.6755,[4,6.452,[-0.434],[0.1916]],[17,0.9178,[0.2215],[-0.4447]]],[24,1.0276,[6,0.5509,[-0.4937],[0.1614]],[27,-0.121,[-0.4016],[0.2901]]]]}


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
    req_daily = max(1.0, (100000 - v) / 30.0)
    run_rate_ratio = math.log((d_last3 + 10.0) / (req_daily + 10.0))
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
    stay_x_rate = staying * math.log1p(d_last3)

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
        run_rate_ratio,
        is_new,
        proj_log,
        med_ratio,
        last_vs_3,
        last_vs_7,
        last_vs_prev,
        recent_share,
        v_per_day,
        ly_std,
        stay_x_rate,
    ]


def score_gbdt(x):
    s = GBDT_MODEL["base"]
    lr = GBDT_MODEL["lr"]
    for node in GBDT_MODEL["trees"]:
        cur = node
        while len(cur) > 1:
            cur = cur[2] if x[cur[0]] <= cur[1] else cur[3]
        s += lr * cur[0]
    return s


def znorm(arr):
    m = sum(arr) / len(arr)
    s = math.sqrt(sum((v - m) ** 2 for v in arr) / len(arr))
    if s <= 1e-12:
        return [0.0 for _ in arr]
    return [(v - m) / s for v in arr]


def score_linear(x):
    xs = [(x[j] - MEANS[j]) / STDS[j] for j in range(len(MEANS))]
    s_log = B_LOG + sum(W_LOG[j] * xs[j] for j in range(len(W_LOG)))
    s_reg = B_REG + sum(W_REG[j] * xs[j] for j in range(len(W_REG)))
    return 0.2 * s_log + 0.8 * s_reg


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

    feats = [features(g, med_ratio) for g in elig]
    lz = znorm([score_linear(x) for x in feats])
    gz = znorm([score_gbdt(x) for x in feats])

    def final_score(i):
        g = elig[i]
        dv = get_active_dv(g)
        days = g.get("days_since_release", len(dv))
        early_fade = -0.25 if (days <= 5 and len(dv) >= 2 and dv[-1] < dv[-2]) else 0.0
        return 0.35 * lz[i] + 0.65 * gz[i] + early_fade

    scored = sorted(
        range(len(elig)),
        key=lambda i: (-final_score(i), elig[i]["id"]),
    )
    return [elig[i]["id"] for i in scored[:limit]]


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
