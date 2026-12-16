"""Interaction map for the praise model: 400,000 pairs with random strategies."""
import json, itertools
import numpy as np
from praise2 import SPACE, KEYS
D = dict(np.load("praise_map.npz")); DL = dict(np.load("praise_map_L.npz"))
y = D["net"]
def onehot(Dd, keys=KEYS):
    cols, names, oh = [], [], {}
    for k in keys:
        oh[k] = [np.isclose(Dd[k], v).astype(float) for v in SPACE[k][1:]]
        for v, c in zip(SPACE[k][1:], oh[k]): cols.append(c); names.append(f"{k}={v}")
    return cols, names, oh
def fit(X, y, ridge=1.0):
    A = X.T @ X + ridge * np.eye(X.shape[1]); A[0, 0] -= ridge
    b = np.linalg.solve(A, X.T @ y); r = y - X @ b
    return b, 1 - r.var() / y.var()
res = {}
cols, names, oh = onehot(D)
rt = [D["d"] < 1, D["o"] > 1, D["likes_pub"] > 0.5]
X0 = np.column_stack([np.ones(len(y))] + cols + [r.astype(float) for r in rt]); _, r2main = fit(X0, y)
res["r2_main"] = r2main
# main-effect ranges (raw means)
res["main"] = {k: {str(v): float(y[np.isclose(D[k], v)].mean()) for v in SPACE[k]} for k in KEYS}
res["range"] = {k: max(m.values()) - min(m.values()) for k, m in res["main"].items()}
# same for belief of caring partners and belief of low-regard partners (can a low-regard giver look caring?)
res["belief_H"] = {k: {str(v): float(D["belief"][np.isclose(D[k], v)].mean()) for v in SPACE[k]} for k in KEYS}
res["belief_L"] = {k: {str(v): float(DL["belief"][np.isclose(DL[k], v)].mean()) for v in SPACE[k]} for k in KEYS}
# pairwise interaction importance
pi = {}
for k1, k2 in itertools.combinations(KEYS, 2):
    extra = [a * b for a in oh[k1] for b in oh[k2]]
    X = np.column_stack([X0] + extra); _, r2 = fit(X, y); pi[f"{k1} x {k2}"] = r2 - r2main
res["pairs"] = sorted(pi.items(), key=lambda t: -t[1])[:10]
# interaction with receiver types: does the effect of each choice differ by type?
res["by_type"] = {}
for tname, mask in (("skeptic", D["d"] < 1), ("secure", D["d"] >= 1), ("much_praised", D["o"] > 1), ("rarely_praised", D["o"] <= 1),
                    ("likes_public", D["likes_pub"] > 0.5), ("dislikes_public", D["likes_pub"] <= 0.5)):
    res["by_type"][tname] = {k: {str(v): float(y[mask & np.isclose(D[k], v)].mean()) for v in SPACE[k]} for k in KEYS}
# best bundle overall and by receiver type, from a full pairwise model
def best_bundle(mask):
    c, n, o = onehot({k: D[k][mask] for k in KEYS})
    inter, inames = [], []
    for k1, k2 in itertools.combinations(KEYS, 2):
        for i, a in enumerate(o[k1]):
            for j, b in enumerate(o[k2]):
                inter.append(a * b); inames.append((f"{k1}={SPACE[k1][i+1]}", f"{k2}={SPACE[k2][j+1]}"))
    X = np.column_stack([np.ones(mask.sum())] + c + inter)
    b, r2 = fit(X, y[mask], ridge=5.0)
    coef = dict(zip(["const"] + n, b[: 1 + len(n)])); icoef = dict(zip(inames, b[1 + len(n):]))
    best, bv = None, -1e9
    for combo in itertools.product(*[SPACE[k] for k in KEYS]):
        on = [f"{k}={v}" for k, v in zip(KEYS, combo) if v != SPACE[k][0]]
        v = coef["const"] + sum(coef[x] for x in on)
        for a_, b_ in itertools.combinations(on, 2): v += icoef.get((a_, b_), 0.0)
        if v > bv: bv, best = v, dict(zip(KEYS, combo))
    return best, bv, r2
res["best"] = {}
for tname, mask in (("all", np.ones(len(y), bool)), ("skeptic_muchpraised", (D["d"] < 1) & (D["o"] > 1)), ("secure_rarelypraised", (D["d"] >= 1) & (D["o"] <= 1)),
                    ("likes_public", D["likes_pub"] > 0.5), ("dislikes_public", D["likes_pub"] <= 0.5)):
    b, bv, r2 = best_bundle(mask); res["best"][tname] = dict(best=b, pred=bv, r2=r2); print(tname, b, round(bv, 2), round(r2, 3), flush=True)
print("R2 main", round(r2main, 3)); print("ranges", {k: round(v, 2) for k, v in sorted(res["range"].items(), key=lambda t: -t[1])})
print("pairs", [(k, round(v * 1000, 2)) for k, v in res["pairs"]])
for k in KEYS: print(k, "H", {a: round(b, 2) for a, b in res["belief_H"][k].items()}, "L", {a: round(b, 2) for a, b in res["belief_L"][k].items()})
json.dump(res, open("praise_map_results.json", "w"), indent=1, default=float)
