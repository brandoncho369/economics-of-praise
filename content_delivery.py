"""Section 6 of 'The Economics of Praise': what is praised and how it is said.
Run: python3 content_delivery.py  (illustrative parameters)

Each compliment is about a trait and is delivered warmly or flatly.
- Trait saturation: the receiver also hears praise for this trait from others at
  rate o per week. Hedonic adaptation is trait-specific and counts ALL praise of
  the trait, so a much-praised trait wears out faster. And because the trait is
  obvious, even a low-regard partner mentions it: k_trait is high (0.85) for a
  saturated trait and low (0.4) for an under-praised one.
- Delivery: a caring partner who is attentive delivers warmly with prob qH;
  the receiver believes a low-regard partner delivers warmly with prob qL < qH.
  A warm compliment multiplies the odds by (qH/qL)/k; a flat one by ((1-qH)/(1-qL))/k,
  which can be below 1: a flat compliment can count as evidence AGAINST.
"""
import math, json
import numpy as np

def run(trait="under", attentive=True, f=2.0, weeks=52, n=2000, seed=0,
        k_sat=0.85, k_under=0.4, o_sat=5.0, o_under=0.3, qH=0.75, qL=0.45,
        warm_if_attentive=0.8, warm_if_distracted=0.45, a=0.25):
    rng = np.random.default_rng(seed)
    k = k_sat if trait == "sat" else k_under
    o = o_sat if trait == "sat" else o_under
    w = warm_if_attentive if attentive else warm_if_distracted
    lw = math.log((qH / qL) / k)
    lf = math.log(((1 - qH) / (1 - qL)) / k)
    rate_term = f - k * f   # Poisson rate difference (high - low)
    p = np.full(n, 0.6); R = np.full(n, o); util = np.zeros(n)
    for t in range(weeks):
        C = rng.poisson(f, n)
        W = rng.binomial(C, w)          # warm deliveries
        Fl = C - W
        logit = np.log(p / (1 - p)) + W * lw + Fl * lf - rate_term
        p = 1 / (1 + np.exp(-logit)); p = np.clip(0.5 + 0.97 * (p - 0.5), 1e-4, 1 - 1e-4)
        hed = (W * 1.0 + Fl * 0.4) * 0.6 / (1 + a * R)
        outside = rng.poisson(o, n)
        R = 0.8 * R + 0.2 * (C + outside)
        util += hed + 3 * p
    # hedonic value per compliment at the steady-state adaptation level, and expected info per compliment (nats)
    Rss = f + o
    hed_per = (w * 1.0 + (1 - w) * 0.4) * 0.6 / (1 + a * Rss)
    info_per = w * lw + (1 - w) * lf - (1 - k)
    return dict(belief=round(float(p.mean()), 3), util=round(float(util.mean() / weeks), 3),
                hed_per=round(hed_per, 3), info_per=round(info_per, 3),
                llr_warm=round(lw, 3), llr_flat=round(lf, 3))

out = {}
for trait in ["sat", "under"]:
    for att in [True, False]:
        out[f"{trait}_{'warm' if att else 'flat'}"] = run(trait, att, seed=11)
print(json.dumps(out, indent=1))

# Which matters more? Effect of switching trait vs switching delivery, on belief
d_trait = (out["under_warm"]["belief"] + out["under_flat"]["belief"] - out["sat_warm"]["belief"] - out["sat_flat"]["belief"]) / 2
d_deliv = (out["sat_warm"]["belief"] + out["under_warm"]["belief"] - out["sat_flat"]["belief"] - out["under_flat"]["belief"]) / 2
print("avg effect of trait choice:", round(d_trait, 3), " avg effect of delivery:", round(d_deliv, 3))
out["effects"] = dict(trait=round(d_trait, 3), delivery=round(d_deliv, 3))

# Robustness: 30 random parameter draws
rng = np.random.default_rng(5); D = 30
wins = dict(under_beats_sat=0, warm_beats_flat=0, delivery_effect_bigger=0, flat_is_negative_evidence=0)
for i in range(D):
    kw = dict(k_sat=rng.uniform(0.7, 0.95), k_under=rng.uniform(0.25, 0.6), o_sat=rng.uniform(2, 8),
              qH=rng.uniform(0.65, 0.85), qL=rng.uniform(0.35, 0.55), warm_if_distracted=rng.uniform(0.35, 0.55),
              a=rng.uniform(0.1, 0.5))
    r = {f"{t}_{d}": run(t, d == "warm", n=500, seed=i, **kw) for t in ["sat", "under"] for d in ["warm", "flat"]}
    wins["under_beats_sat"] += (r["under_warm"]["hed_per"] > r["sat_warm"]["hed_per"]) and (r["under_warm"]["info_per"] > r["sat_warm"]["info_per"])
    wins["warm_beats_flat"] += (r["sat_warm"]["belief"] > r["sat_flat"]["belief"]) and (r["under_warm"]["belief"] > r["under_flat"]["belief"])
    dt = (r["under_warm"]["belief"] + r["under_flat"]["belief"] - r["sat_warm"]["belief"] - r["sat_flat"]["belief"]) / 2
    dd = (r["sat_warm"]["belief"] + r["under_warm"]["belief"] - r["sat_flat"]["belief"] - r["under_flat"]["belief"]) / 2
    wins["delivery_effect_bigger"] += dd > dt
    wins["flat_is_negative_evidence"] += r["sat_warm"]["llr_flat"] < 0
    wins["flat_negative_only_on_saturated"] = wins.get("flat_negative_only_on_saturated", 0) + ((r["sat_warm"]["llr_flat"] < 0) and (r["under_warm"]["llr_flat"] > 0))
out["robustness"] = {k: f"{v}/{D}" for k, v in wins.items()}
print(out["robustness"])
json.dump(out, open("content_delivery_results.json", "w"), indent=1)
