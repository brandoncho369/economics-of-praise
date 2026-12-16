"""Experiments for the integrated praise model. Writes praise2_results.json."""
import json, itertools
import numpy as np
from multiprocessing import Pool
from praise2 import Pairs, summary, SPACE, KEYS, BASELINE, RECOMMENDED, P

def var(b, **kw): s = dict(b); s.update(kw); return s

def job(a):
    strat, seed, pover, recv = a
    m = Pairs(pover, seed=seed, strat=strat, receiver=recv).run()
    out = summary(m)
    # by receiver type
    for name, sel in (("skeptic", m.d < 1), ("secure", m.d >= 1), ("likes_pub", m.likes_pub), ("dislikes_pub", ~m.likes_pub),
                      ("sat", m.o > 1), ("unsat", m.o <= 1)):
        out["net_" + name] = float(m.net[m.H & sel].mean())
        out["belief_" + name] = float(m.belief[m.H & sel].mean())
    return out

def avg(rs):
    return {k: float(np.mean([r[k] for r in rs])) for k in rs[0]}

def batch(pool, cfgs, seeds=4):
    jobs = [(c[0], s, c[1], c[2]) for c in cfgs for s in range(seeds)]
    res = pool.map(job, jobs)
    return [avg(res[i * seeds:(i + 1) * seeds]) for i in range(len(cfgs))]

def map_job(seed):
    m = Pairs(dict(n=50000), seed=100 + seed, random_strats=True).run()
    sel = m.H
    cols = {k: m.S[k][sel] for k in KEYS}
    cols.update(net=m.net[sel], util=m.util[sel], belief=m.belief[sel], d=m.d[sel], o=m.o[sel],
                likes_pub=m.likes_pub[sel].astype(float), favors=m.favors[sel])
    # low-regard partners: how well do receivers see through each strategy?
    cols_L = {k: m.S[k][~sel] for k in KEYS}; cols_L["belief"] = m.belief[~sel]
    return cols, cols_L

RANGES = dict(a=(0.1, 0.4), k0=(0.15, 0.5), f0=(2.0, 5.0), k_spec=(0.1, 0.35), under_mult=(0.3, 0.8), pub_mult=(0.3, 0.8),
              qH=(0.65, 0.85), lam=(1.5, 3.0), sec=(2.0, 4.0), drift=(0.94, 0.99), c_gen=(0.08, 0.25), c_spec=(0.5, 1.3),
              flat_pleasure=(0.2, 0.7), notice_scale=(2.0, 10.0), favor=(0.2, 0.8), o_hi=(2.0, 10.0))
TESTS = {
    "rec": RECOMMENDED, "base": BASELINE,
    "g2": var(RECOMMENDED, g=2), "g10": var(RECOMMENDED, g=10),
    "s0": var(RECOMMENDED, s=0), "u0": var(RECOMMENDED, u=0.0), "flat": var(RECOMMENDED, warm=0.45),
    "random": var(RECOMMENDED, floor=0), "forget": var(RECOMMENDED, rem=0.6),
    "pricey": var(RECOMMENDED, gift=2), "butter": var(RECOMMENDED, req=0.3), "public": var(RECOMMENDED, pub=0.3),
}

def sens_job(a):
    i, pd = a
    out = {}
    for name, st in TESTS.items():
        pp = dict(n=20000); pp.update(pd)
        m = Pairs(pp, seed=500 + i, strat=st).run()
        s = summary(m)
        out[name] = dict(net=s["net"], belief=s["belief_H"], favors=s["favors"],
                         net_like=float(m.net[m.H & m.likes_pub].mean()), net_dislike=float(m.net[m.H & ~m.likes_pub].mean()))
    return out

if __name__ == "__main__":
    import sys
    parts = sys.argv[1:]
    try: R = json.load(open("praise2_results.json"))
    except Exception: R = {}
    def save(): json.dump(R, open("praise2_results.json", "w"), indent=0, default=float)
    with Pool(2) as pool:
        if "sweeps" in parts:
            cfg = {"baseline": (BASELINE, None, None), "recommended": (RECOMMENDED, None, None)}
            for k in KEYS:
                for v in SPACE[k]: cfg[f"rec_{k}={v}"] = (var(RECOMMENDED, **{k: v}), None, None)
                cfg[f"base_add_{k}"] = (var(BASELINE, **{k: RECOMMENDED[k]}), None, None)
            names = list(cfg); out = batch(pool, [cfg[k] for k in names])
            R["sweeps"] = dict(zip(names, out)); save()
            print("headline", {k: (round(R["sweeps"][k]["net"], 2), round(R["sweeps"][k]["belief_H"], 2), round(R["sweeps"][k]["gap"], 2)) for k in ("baseline", "recommended")})
            for k in KEYS:
                print(k, {v: (round(R["sweeps"][f"rec_{k}={v}"]["net"], 2), round(R["sweeps"][f"rec_{k}={v}"]["belief_H"], 2)) for v in SPACE[k]},
                      "| add to baseline:", round(R["sweeps"][f"base_add_{k}"]["net"] - R["sweeps"]["baseline"]["net"], 2), flush=True)
        if "new" in parts:
            cfg = {}
            for o in (0.0, 0.5, 2.0, 5.0, 10.0):
                for u in (0.0, 1.0):
                    cfg[f"o{o}_u{u}"] = (var(RECOMMENDED, u=u), None, dict(o=o))
            for lp in (True, False):
                for pub in (0.0, 0.3):
                    cfg[f"likes{int(lp)}_pub{pub}"] = (var(RECOMMENDED, pub=pub), None, dict(likes_pub=lp))
            for rq in (0.0, 0.1, 0.3, 0.5):
                cfg[f"req{rq}"] = (var(RECOMMENDED, req=rq), None, None)
            for d in (1.0, 0.5):
                for g, s in ((3, 0), (0, 1), (6, 0), (0, 2), (2, 1)):
                    cfg[f"d{d}_g{g}_s{s}"] = (var(RECOMMENDED, g=g, s=s), None, dict(d=d))
            names = list(cfg); out = batch(pool, [cfg[k] for k in names])
            R["new"] = dict(zip(names, out)); save()
            for k in names: print(k, round(R["new"][k]["net"], 2), round(R["new"][k]["belief_H"], 2), round(R["new"][k]["favors"], 2), round(R["new"][k]["gap"], 2), flush=True)
        if "map" in parts:
            res = pool.map(map_job, range(8))
            H = {k: np.concatenate([r[0][k] for r in res]) for k in res[0][0]}
            Lc = {k: np.concatenate([r[1][k] for r in res]) for k in res[0][1]}
            np.savez_compressed("praise_map.npz", **H); np.savez_compressed("praise_map_L.npz", **Lc)
            print("map done", len(H["net"]), flush=True)
        if "sens" in parts:
            rng = np.random.default_rng(7); K = 64
            cut = {k: rng.permutation(K) for k in RANGES}
            draws = [{k: lo + (cut[k][i] + rng.random()) / K * (hi - lo) for k, (lo, hi) in RANGES.items()} for i in range(K)]
            res = pool.map(sens_job, [(i, draws[i]) for i in range(K)])
            R["sens"] = dict(draws=draws, res=res); save(); print("sens done", flush=True)
