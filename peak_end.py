"""Peak-end timing of praise: the same seven compliments in a week, placed differently.
Experienced value adds up each day's pleasure (with diminishing sensitivity within a day);
remembered value follows the peak-end rule: the average of the best day and the last day."""
import numpy as np, json
rng = np.random.default_rng(0)
def day_value(k, base, a=0.5):
    # k compliments in one day; each extra one in the same day adds less (diminishing sensitivity)
    return sum(1.0 / (1 + a * i) for i in range(int(k))) + base
def week(plan, base_sd=0.4, n=20000):
    exp_v, mem_v = [], []
    for _ in range(n):
        base = rng.normal(0, base_sd, 7)            # the rest of each day: good days and bad days
        days = np.array([day_value(k, b) for k, b in zip(plan, base)])
        exp_v.append(days.sum() / 7); mem_v.append(0.5 * (days.max() + days[-1]))
    return float(np.mean(exp_v)), float(np.mean(mem_v))
plans = {
    "Spread evenly (one a day)": [1, 1, 1, 1, 1, 1, 1],
    "Saved for the weekend (end-loaded)": [0, 0, 0, 0, 1, 3, 3],
    "One big day midweek": [0, 0, 0, 7, 0, 0, 0],
    "Mostly even, ending strong": [1, 1, 1, 0, 1, 1, 2],
    "Front-loaded, then nothing": [3, 3, 1, 0, 0, 0, 0],
}
R = {k: dict(zip(("experienced", "remembered"), week(v))) for k, v in plans.items()}
for k, v in R.items(): print(f"{k:38s} experienced {v['experienced']:.3f}  remembered {v['remembered']:.3f}")
json.dump(R, open("peak_end_results.json", "w"), indent=1)
