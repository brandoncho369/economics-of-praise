"""
The Economics of Praise -- v2 integrated engine (vectorized, numpy).

Every mechanism in the paper runs at once, for tens of thousands of giver-receiver pairs:
how often (generic and specific), what is praised (overlooked vs much-praised traits), how it is
said (warm vs flat), timing (reliable floor vs random), expected occasions, gifts (price vs
thought), and three new variables: praise from strangers, public vs private praise, and praise
that comes right before a request ("buttering up").

A receiver does not know whether the giver's regard is high (H) or low (L). They know the giver's
style and update by Bayes' rule on what arrives each week. Weekly receiver utility = pleasure
(with adaptation) + security (3 x belief) + news (gains/losses vs expectation, loss aversion).
Brandon Cho, 2026. Parameters are illustrative assumptions, not estimates.
"""
import numpy as np

SPACE = dict(
    g=[0, 1, 2, 3, 4, 6, 8, 10],          # generic compliments per week
    s=[0, 0.5, 1, 2, 3],                   # specific compliments per week
    u=[0.0, 0.5, 1.0],                     # share aimed at overlooked (under-praised) traits
    warm=[0.45, 0.8],                      # chance a compliment is delivered warmly (distracted vs attentive)
    pub=[0.0, 0.3],                        # share given in public
    req=[0.0, 0.3],                        # share followed by a request (buttering up)
    floor=[0, 1],                          # reliable routine (1) or random timing (0)
    rem=[0.6, 0.95],                       # chance of remembering an expected occasion
    gift=[0, 1, 2, 3],                     # 0 none, 1 cheap generic, 2 expensive generic, 3 thoughtful
)
KEYS = list(SPACE)
BASELINE = dict(g=3, s=0.5, u=0.0, warm=0.45, pub=0.0, req=0.0, floor=0, rem=0.6, gift=2)
RECOMMENDED = dict(g=2, s=1, u=1.0, warm=0.8, pub=0.0, req=0.0, floor=1, rem=0.95, gift=3)

P = dict(
    n=50000, weeks=52, prior=0.6, share_H=0.7, drift=0.97, sec=3.0, lam=2.25, news=0.3,
    a=0.25, k0=0.3, f0=3.0, k_spec=0.2, under_mult=0.5, pub_mult=0.5,
    qH=0.75, qL=0.45, flat_pleasure=0.4, h_gen=0.5, h_spec=1.0,
    pub_like=1.4, pub_dislike=0.5,
    notice_scale=5.0, manip_pleasure=0.5,
    c_gen=0.15, c_spec=0.9, c_warm=0.05, c_under=0.10, c_pub=0.2, favor=0.4,
    occ_weeks=(10, 23, 36, 49), occ_good=0.3, occ_bad=0.9, rem_L=0.5,
    gift_price=(0.0, 0.3, 1.5, 0.5), gift_k=(1.0, 0.9, 0.85, 0.3), gift_pleasure=(0.0, 0.8, 1.0, 2.0),
    thought_H=0.9, thought_L=0.3,
    # receiver types
    p_skeptic=0.3, skeptic_d=0.5, p_saturated=0.5, o_lo=0.5, o_hi=5.0, p_likes_pub=0.5,
)

def k_freq(f, p):
    return 1 - (1 - p["k0"]) * np.exp(-np.asarray(f, float) / p["f0"])

class Pairs:
    def __init__(self, p=None, seed=0, strat=None, random_strats=False, receiver=None):
        self.p = dict(P); self.p.update(p or {}); p = self.p
        rng = self.rng = np.random.default_rng(seed)
        n = p["n"]
        self.H = rng.random(n) < p["share_H"]
        # receiver types
        self.d = np.where(rng.random(n) < p["p_skeptic"], p["skeptic_d"], 1.0)
        self.o = np.where(rng.random(n) < p["p_saturated"], p["o_hi"], p["o_lo"])   # stranger praise per week on much-praised traits
        self.likes_pub = rng.random(n) < p["p_likes_pub"]
        if receiver:
            for k, v in receiver.items(): setattr(self, k, np.full(n, v) if not isinstance(v, np.ndarray) else v)
        # giver strategies
        self.S = {}
        for k in KEYS:
            if random_strats: self.S[k] = rng.choice(SPACE[k], n).astype(float)
            else: self.S[k] = np.full(n, float((strat or BASELINE)[k]))

    def run(self):
        p, rng, S = self.p, self.rng, self.S
        n = p["n"]; H = self.H
        logit = np.full(n, np.log(p["prior"] / (1 - p["prior"])))
        R_sat = np.zeros(n); R_und = np.zeros(n); Eg = S["g"].copy()
        util = np.zeros(n); cost = np.zeros(n); favors = np.zeros(n); reqs_seen = np.zeros(n)
        kf = k_freq(S["g"], p)
        # cells: (kind generic/specific) x (trait saturated/under) x (private/public)
        cells = []
        for kind, base, kk in (("gen", S["g"], kf), ("spec", S["s"], np.full(n, p["k_spec"]))):
            for trait, tshare, tm in (("sat", 1 - S["u"], 1.0), ("und", S["u"], p["under_mult"])):
                for venue, vshare, vm in (("prv", 1 - S["pub"], 1.0), ("pub", S["pub"], p["pub_mult"])):
                    rateH = base * tshare * vshare
                    k = np.clip(kk * tm * vm, 0.02, 1.0)
                    cells.append((kind, trait, venue, rateH, k))
        lqw = np.log(p["qH"] / p["qL"]); lqf = np.log((1 - p["qH"]) / (1 - p["qL"]))
        traj_H, traj_L = [], []
        for t in range(p["weeks"]):
            notice = 1 - np.exp(-reqs_seen / p["notice_scale"])          # how much the receiver has noticed buttering up
            credible = np.clip(1 - 2 * S["req"] * notice, 0, 1)            # how much praise still counts as evidence
            llr = np.zeros(n); pleasure = np.zeros(n); G_total = np.zeros(n)
            new_sat = np.zeros(n); new_und = np.zeros(n)
            for kind, trait, venue, rateH, k in cells:
                if not np.any(rateH > 0): continue
                actual = np.where(H, rateH, rateH * k)
                cnt = rng.poisson(actual)
                if kind == "gen": G_total += cnt
                warm_p = np.where(H, S["warm"], p["qL"])
                nw = rng.binomial(cnt, warm_p); nf = cnt - nw
                # evidence: arrival-rate likelihood ratio (shrunk if praise looks instrumental), plus delivery
                k_eff = k + (1 - k) * (1 - credible)
                ev = cnt * np.log(1 / k_eff) - (1 - k_eff) * rateH + nw * lqw + nf * lqf
                dd = self.d if kind == "gen" else 1 - 0.4 * (1 - self.d)
                llr += dd * ev
                # pleasure with adaptation; much-praised traits are also praised by strangers
                h = p["h_gen"] if kind == "gen" else p["h_spec"]
                a = p["a"] if kind == "gen" else p["a"] / 3
                R = R_sat if trait == "sat" else R_und
                mult = (nw + p["flat_pleasure"] * nf) * h / (1 + a * R)
                if venue == "pub": mult = mult * np.where(self.likes_pub, p["pub_like"], p["pub_dislike"])
                mult = mult * (1 - p["manip_pleasure"] * S["req"] * notice)
                pleasure += mult
                if trait == "sat": new_sat += cnt
                else: new_und += cnt
                # giver effort
                c = (p["c_gen"] if kind == "gen" else p["c_spec"]) + p["c_warm"] * (S["warm"] > 0.5) + \
                    p["c_under"] * (trait == "und") + p["c_pub"] * (venue == "pub")
                cost += cnt * c
            # routine vs random: a reliable floor removes most week-to-week shortfalls in generic praise
            shortfall = np.where(S["floor"] > 0, 0.25, 1.0)
            diff = (G_total - Eg)
            news = np.where(diff >= 0, p["news"] * diff, p["news"] * p["lam"] * diff * shortfall)
            # buttering up: some compliments are followed by requests
            req_n = rng.binomial(G_total.astype(int), S["req"])
            reqs_seen += req_n; favors += req_n * p["favor"]
            # expected occasions and gifts
            if t in p["occ_weeks"]:
                remp = np.where(H, S["rem"], p["rem_L"])
                remembered = rng.random(n) < remp
                news += np.where(remembered, p["occ_good"], -p["occ_bad"] * p["lam"])
                llr += np.where(remembered, np.log(S["rem"] / p["rem_L"]), np.log((1 - S["rem"]) / (1 - p["rem_L"])))
                gi = S["gift"].astype(int)
                has_gift = remembered & (gi > 0)
                price = np.array(p["gift_price"])[gi]; gk = np.array(p["gift_k"])[gi]; gpl = np.array(p["gift_pleasure"])[gi]
                thoughtful = (gi == 3) & (rng.random(n) < np.where(H, p["thought_H"], p["thought_L"]))
                gpl_eff = np.where(gi == 3, np.where(thoughtful, gpl, p["gift_pleasure"][1]), gpl)
                pleasure += np.where(has_gift, gpl_eff, 0)
                # a thoughtful gift is evidence; price alone is not
                llr += np.where(has_gift & (gi == 3), np.where(thoughtful, np.log(p["thought_H"] / p["thought_L"]),
                                                               np.log((1 - p["thought_H"]) / (1 - p["thought_L"]))), 0)
                cost += np.where(has_gift, price + 0.0, 0)
            logit = logit + llr
            pb = 1 / (1 + np.exp(-logit))
            pb = 0.5 + p["drift"] * (pb - 0.5)
            pb = np.clip(pb, 1e-4, 1 - 1e-4)
            logit = np.log(pb / (1 - pb))
            # adaptation: much-praised traits adapt to all praise, including strangers'
            R_sat = 0.8 * R_sat + 0.2 * (new_sat + self.o)
            R_und = 0.8 * R_und + 0.2 * new_und
            Eg = 0.8 * Eg + 0.2 * G_total
            util += pleasure + p["sec"] * pb + news
            traj_H.append(float(pb[H].mean())); traj_L.append(float(pb[~H].mean()) if (~H).any() else 0)
        W = p["weeks"]
        self.util = util / W; self.cost = cost / W; self.favors = favors / W
        self.belief = pb; self.traj = (traj_H, traj_L)
        self.net = self.util - self.cost
        return self

def summary(m, sel=None):
    H = m.H if sel is None else (m.H & sel)
    L = (~m.H) if sel is None else (~m.H & sel)
    return dict(util=float(m.util[H].mean()), cost=float(m.cost[H].mean()), net=float(m.net[H].mean()),
                belief_H=float(m.belief[H].mean()), belief_L=float(m.belief[L].mean()) if L.any() else 0.0,
                gap=float(m.belief[H].mean() - (m.belief[L].mean() if L.any() else 0.0)),
                favors=float(m.favors[H].mean()))

if __name__ == "__main__":
    import time
    for name, st in (("baseline", BASELINE), ("recommended", RECOMMENDED)):
        t = time.time(); m = Pairs(seed=1, strat=st).run()
        print(name, {k: round(v, 3) for k, v in summary(m).items()}, f"{time.time()-t:.1f}s")
