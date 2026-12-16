"""Simulations for 'The Economics of Praise'. All parameters are illustrative.

A receiver is unsure whether a partner's regard is high (H) or low (L).
Each week the partner sends generic compliments (cheap) and specific compliments
(require attention). The receiver updates beliefs by Bayes' rule on the counts,
and gets weekly utility from three sources:
  hedonic  - each compliment feels good, less so as the receiver adapts
  security - utility from believing the regard is high, phi(p) = 3p
  news     - gain/loss vs what the receiver expected this week (loss aversion 2.25)
Run: python3 praise.py
"""
import json, math
import numpy as np

LAM = 2.25

def k_generic(f, k0=0.3, f0=3.0):
    """Low-regard partner's generic rate as a fraction of the high-regard rate.
    Habitual praise is sent regardless of feeling, so the ratio rises toward 1."""
    return 1 - (1 - k0) * math.exp(-f / f0)

def simulate(g, s, weeks=52, n=2000, true_high=True, d=1.0, suspicion=0.0,
             schedule="random", floor=0.0, k_s=0.2, seed=0, a=0.25, ret_traj=False):
    """g, s: generic and specific compliments per week (high-regard rates).
    d: receiver's trust in positive signals (1 = full; low self-view < 1).
    suspicion: probability the receiver assigns to an ulterior motive, which
               makes even a low-regard partner praise like a high one.
    schedule: 'random' (Poisson), 'fixed' (same count every week),
              'floor' (fixed floor + Poisson extras with same mean)."""
    rng = np.random.default_rng(seed)
    kg = k_generic(g)
    # effective low-type rates as the receiver models them
    gL = g * (kg * (1 - suspicion) + suspicion)
    sL = s * (k_s * (1 - suspicion) + suspicion)
    gH, sH = g, s
    if not true_high:
        g_true, s_true = g * kg, s * k_s
    else:
        g_true, s_true = g, s
    p = np.full(n, 0.6)
    R = np.zeros(n)          # adaptation level (EMA of compliments)
    Rs = np.zeros(n)
    util = np.zeros(n)
    traj = []
    for t in range(weeks):
        # draw counts
        if schedule == "fixed":
            G = np.full(n, round(g_true)); S = rng.poisson(s_true, n)
        elif schedule == "floor":
            fl = math.floor(g_true * floor)
            G = fl + rng.poisson(max(g_true - fl, 0), n); S = rng.poisson(s_true, n)
        else:
            G = rng.poisson(g_true, n); S = rng.poisson(s_true, n)
        # Bayes on Poisson counts (log-likelihood ratio), damped by trust d
        llr = np.zeros(n)
        if g > 0:
            llr += G * math.log(gH / gL) - (gH - gL)
        if s > 0:
            llr += S * math.log(sH / sL) - (sH - sL)
        logit = np.log(p / (1 - p)) + d * llr
        p = 1 / (1 + np.exp(-logit))
        p = 0.5 + 0.97 * (p - 0.5)      # memory fades; doubt creeps back
        p = np.clip(p, 1e-4, 1 - 1e-4)
        # hedonic value with adaptation (specific adapts 3x slower)
        hed = (G * 0.5) / (1 + a * R) + (S * 1.0) / (1 + (a / 3) * Rs)
        R = 0.8 * R + 0.2 * G
        Rs = 0.8 * Rs + 0.2 * S
        # news utility on generic counts vs expectation
        expG = g_true if schedule != "fixed" else round(g_true)
        diff = G - expG
        news = np.where(diff >= 0, 0.3 * diff, 0.3 * LAM * diff)
        util += hed + 3 * p + news
        if ret_traj: traj.append(float(p.mean()))
    out = dict(util=float(util.mean() / weeks), belief=float(p.mean()))
    if ret_traj: out["traj"] = traj
    return out

def info_bits(rate_H, rate_L):
    """Expected KL information (bits) per week from observing one Poisson count."""
    if rate_H <= 0: return 0.0
    kl = rate_H * math.log(rate_H / rate_L) - (rate_H - rate_L)
    return kl / math.log(2)

out = {}

# E1. Inflation: information per compliment and receiver belief vs frequency
e1 = []
for f in [0.5, 1, 2, 3, 4, 6, 8, 10, 14]:
    ig = info_bits(f, f * k_generic(f)) / f
    is_ = info_bits(f, f * 0.2) / f
    bg = simulate(g=f, s=0, seed=1)["belief"]
    bs = simulate(g=0, s=f, seed=1)["belief"]
    e1.append(dict(f=f, bits_per_generic=round(ig, 3), bits_per_specific=round(is_, 3),
                   belief_generic=round(bg, 3), belief_specific=round(bs, 3)))
out["E1_inflation"] = e1
print("E1", *e1, sep="\n ")

# E2. Receivers and givers: trust d, suspicion, picky vs effusive giver
e2 = {}
for d in [1.0, 0.6, 0.3]:
    e2[f"d={d}"] = dict(generic=round(simulate(g=3, s=0, d=d, seed=2)["belief"], 3),
                        specific=round(simulate(g=0, s=1, d=d, seed=2)["belief"], 3),
                        mix=round(simulate(g=3, s=1, d=d, seed=2)["belief"], 3))
for m in [0.0, 0.3, 0.6]:
    e2[f"suspicion={m}"] = dict(generic=round(simulate(g=3, s=0, suspicion=m, seed=3)["belief"], 3),
                                specific=round(simulate(g=0, s=1, suspicion=m, seed=3)["belief"], 3))
# picky (1/wk) vs effusive (10/wk) giver: belief after 1 year, and value of ONE extra compliment
for name, f in [("picky", 1), ("effusive", 10)]:
    lr = math.log(f / (f * k_generic(f)))  # log-likelihood ratio of one extra compliment
    e2[f"giver_{name}"] = dict(rate=f, llr_one_compliment=round(lr, 3),
                               belief=round(simulate(g=f, s=0, seed=4)["belief"], 3))
out["E2_types"] = e2
print("E2", json.dumps(e2, indent=1))

# E3. Timing: same mean rate (3 generic/week), different schedules
e3 = {}
for sch, fl in [("fixed", 0), ("random", 0), ("floor", 0.67)]:
    r = simulate(g=3, s=0.5, schedule=sch, floor=fl, seed=5)
    e3[sch] = dict(util=round(r["util"], 3), belief=round(r["belief"], 3))
out["E3_timing"] = e3
print("E3", e3)

# E4. Optimal mix: receiver utility minus giver effort cost, over a grid
cg, cs = 0.15, 0.9   # giver cost per generic / per specific compliment
grid = []
for g in [0, 1, 2, 3, 4, 6, 8, 10, 14]:
    for s in [0, 0.5, 1, 1.5, 2, 3, 4]:
        r = simulate(g=g, s=s, n=800, seed=6)
        net = r["util"] - cg * g - cs * s
        grid.append(dict(g=g, s=s, util=round(r["util"], 3), net=round(net, 3), belief=round(r["belief"], 3)))
best = max(grid, key=lambda x: x["net"])
out["E4_grid"] = grid; out["E4_best"] = best
print("E4 best", best)
# generic-only and specific-only optima
print(" generic-only best", max([x for x in grid if x["s"] == 0], key=lambda x: x["net"]))
print(" specific-only best", max([x for x in grid if x["g"] == 0], key=lambda x: x["net"]))

json.dump(out, open("/home/claude/praise/results.json", "w"), indent=1)

# E3b. Reliable floor + extras the receiver only partly anticipates
def simulate_floor(antic, g=3, floor_n=2, s=0.5, weeks=52, n=2000, seed=7):
    """Floor of floor_n generic per week (fully expected) plus Poisson extras with
    mean g - floor_n. Receiver expects floor + antic * mean extras (antic = 1 is
    full rational anticipation; < 1 means extras are partly a surprise)."""
    rng = np.random.default_rng(seed)
    extra = g - floor_n
    kg = k_generic(g); gL = g * kg; sL = s * 0.2
    p = np.full(n, 0.6); R = np.zeros(n); Rs = np.zeros(n); util = np.zeros(n)
    for t in range(weeks):
        G = floor_n + rng.poisson(extra, n); S = rng.poisson(s, n)
        llr = G * math.log(g / gL) - (g - gL) + S * math.log(s / sL) - (s - sL)
        p = 1 / (1 + np.exp(-(np.log(p / (1 - p)) + llr))); p = np.clip(0.5 + 0.97 * (p - 0.5), 1e-4, 1 - 1e-4)
        hed = (G * 0.5) / (1 + 0.25 * R) + S / (1 + 0.25 / 3 * Rs)
        R = 0.8 * R + 0.2 * G; Rs = 0.8 * Rs + 0.2 * S
        diff = G - (floor_n + antic * extra)
        news = np.where(diff >= 0, 0.3 * diff, 0.3 * LAM * diff)
        util += hed + 3 * p + news
    return round(float(util.mean() / weeks), 3)

e3b = {f"antic={a}": simulate_floor(a) for a in [1.0, 0.5, 0.0]}
e3b["random_no_floor_antic=1"] = round(simulate(g=3, s=0.5, schedule="random", seed=7)["util"], 3)
out["E3b_floor_surprise"] = e3b
print("E3b", e3b)

# Expected occasions: giving vs forgetting an expected gesture (news utility, value v=1)
out["E5_expected_occasion"] = dict(give_expected=0.0, forget_expected=-LAM * 1.0,
                                   give_unexpected=1.0, note="news utility only; consumption utility equal")

# Robustness: perturb key parameters 30 times
rng = np.random.default_rng(42)
wins = dict(generic_belief_interior_peak=0, specific_beats_generic_at_8=0, mix_beats_both=0,
            picky_more_informative=0, floor_beats_random=0)
D = 30
for i in range(D):
    k0 = rng.uniform(0.15, 0.5); f0 = rng.uniform(1.5, 5); ks = rng.uniform(0.1, 0.4)
    a = rng.uniform(0.1, 0.5); cg = rng.uniform(0.05, 0.3); cs = rng.uniform(0.5, 1.5)
    kg_ = lambda f: 1 - (1 - k0) * math.exp(-f / f0)
    globals()['k_generic'] = lambda f, k0=k0, f0=f0: 1 - (1 - k0) * math.exp(-f / f0)
    bel = [simulate(g=f, s=0, n=400, a=a, seed=i)["belief"] for f in [0.5, 1, 2, 3, 4, 6, 8, 10, 14]]
    imax = int(np.argmax(bel))
    wins["generic_belief_interior_peak"] += (0 < imax < len(bel) - 1) or (bel[-1] < max(bel) - 0.05)
    wins["specific_beats_generic_at_8"] += simulate(g=0, s=8, n=400, k_s=ks, a=a, seed=i)["belief"] > bel[6]
    nets = {}
    for g in [0, 1, 2, 3, 4, 6]:
        for s in [0, 0.5, 1, 1.5, 2, 3]:
            nets[(g, s)] = simulate(g=g, s=s, n=300, k_s=ks, a=a, seed=i)["util"] - cg * g - cs * s
    bg, bs = max(v for (g, s), v in nets.items() if s == 0), max(v for (g, s), v in nets.items() if g == 0)
    wins["mix_beats_both"] += max(nets.values()) > max(bg, bs) + 1e-9
    wins["picky_more_informative"] += math.log(1 / k_generic(1)) > math.log(1 / k_generic(10))
    wins["floor_beats_random"] += simulate(g=3, s=0.5, schedule="floor", floor=0.67, n=400, a=a, seed=i)["util"] > \
                                  simulate(g=3, s=0.5, schedule="random", n=400, a=a, seed=i)["util"]
out["robustness"] = {k: f"{v}/{D}" for k, v in wins.items()}
print("robust", out["robustness"])
json.dump(out, open("/home/claude/praise/results.json", "w"), indent=1)
