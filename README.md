# The Economics of Praise — simulation code

Replication code for **"The Economics of Praise"** by Brandon Cho (Rice University, working paper, 2026).

All parameters are illustrative. The simulations show what the model implies under its assumptions, not how real couples behave.

## Files

| File | What it produces | Paper section |
| --- | --- | --- |
| `praise.py` | Inflation, picky vs. generous givers, receivers, timing, gifts, optimal mix | 4–5, 7–9 |
| `content_delivery.py` | Trait saturation and warm vs. flat delivery | 6 |
| `peak_end.py` | Peak-end timing of compliments over a week | 7.4 |
| `praise2.py` | Integrated 50,000-couple model (stranger praise, public praise, buttering up) | 10 |
| `exp_praise2.py` | Experiments, strategy comparisons and sensitivity analysis on `praise2.py` | 10 |
| `analyze_praise_map.py` | Importance ranking and interactions from random strategies | 10.3–10.4 |

## Running

Requires Python 3.9+ and NumPy.

```bash
pip install numpy
python3 praise.py
python3 content_delivery.py
python3 peak_end.py
python3 exp_praise2.py
python3 analyze_praise_map.py
```

Random seeds are fixed, so results reproduce exactly.
