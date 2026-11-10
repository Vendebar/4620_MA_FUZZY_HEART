"""
rule_coverage.py -- helper for deciding which Mamdani rules you actually need.
 
For every row in the CSV it asks YOUR membership functions how strongly each
input value belongs to each fuzzy set, then records which combination of sets
that row lands in. At the end you get:
 
  * every possible combination of sets (the full rule grid)
  * how many rows land in each combination
  * the class breakdown of those rows (helps pick the rule consequent)
  * which combinations never occur (rules you can likely skip)
 
Two counting modes are reported side by side:
 
  dominant : each row counts once, in the combo made of its highest-membership
             set per variable (crisp "where does this patient mostly sit").
  firing   : each row contributes to EVERY combo whose sets all have
             membership >= ALPHA, weighted by min(memberships) -- i.e. the
             Mamdani AND firing strength. This shows rules that would fire
             partially even if they are never the dominant one.
 
Usage:
    python rule_coverage.py
Edit the CONFIG and PLUG-IN sections first.
"""
 
import itertools
import sys
import numpy as np
import pandas as pd
 
# ============================================================================
# CONFIG
# ============================================================================
CSV_PATH = ".\\data\\heart_clean.csv"   # or your cleaned csv
HAS_HEADER = True                      # raw UCI file has no header row
CLEVELAND_COLS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num", "disease", "split",
]
TARGET_COL = None         # set to None if you don't want class breakdowns
BINARIZE_TARGET = True     # num 0 -> 0, num 1-4 -> 1
ALPHA = 0.1                # minimum membership for a set to count as "active"
OUT_PATH = "rule_coverage.csv"
 
# The input variables of your FIS and the names of their fuzzy sets, in the
# order you want them listed. Names must match what your membership code uses.
class LinguisticVariable:
    """A quantity described in words, e.g. temperature in {cold, comfortable, hot}."""

    def __init__(self, name, unit, universe, terms):
        self.name = name
        self.unit = unit
        self.universe = universe  # the values the variable can take
        self.terms = terms        # {word: membership function}

    def fuzzify(self, value):
        """Crisp value -> membership degree in every term."""
        return {term: float(mf(value)) for term, mf in self.terms.items()}
#Age Fuzzy Sets (age)

def triangle_mf(x, abc):
    """abc is a vector of floats to define triangle points"""
    a, b, c = abc

    left_slope = np.where(b > a, (x - a) / (b - a + 1e-15), np.where(x >= a, 1, 0))
    right_slope = np.where(c > b, (c - x) / (c - b + 1e-15), np.where(x <= c, 1, 0))

    return np.maximum(0, np.minimum(left_slope, right_slope))

def trapezoidal_mf(x, abcd):
    """abcd is a vector of floats to define trapezoid points"""
    a, b, c, d = abcd
    #to allow for vertical trapezoid boundries (normally a divide by 0 error)
    left_slope = np.where(b > a, (x - a) / (b - a + 1e-15), np.where(x >= a, 1, 0))
    right_slope = np.where(d > c, (d - x) / (d - c + 1e-15), np.where(x <= d, 1, 0))

    return np.maximum(0, np.minimum(left_slope, np.minimum(1, right_slope)))

def left_shoulder_trapezoidal_mf(x, cd):
    """abcd is a vector of floats to define trapezoid points"""
    c, d = cd
    return np.maximum(0, np.minimum(1, (d-x)/(d-c + 1e-15)))

def right_shoulder_trapezoidal_mf(x, ab):
    """abcd is a vector of floats to define trapezoid points"""
    a, b = ab
    return np.maximum(0, np.minimum((x-a)/(b-a + 1e-15), 1))

age_space = np.linspace(0, 100, 401)

#Copy/paste this into main when we have the categories we want
AGE_YOUNG_SHAPE = [20, 20, 40, 45]
AGE_MIDDLE_SHAPE = [40, 45, 60, 65]
AGE_OLD_SHAPE = [60, 65, 80, 85]
AGE_VERYOLD_SHAPE = [80, 85]

BP_NORMAL_SHAPE = [80, 80, 120, 140]
BP_HIGH_SHAPE = [120, 140, 180, 200]
BP_VERYHIGH_SHAPE = [180, 200]

HR_LOW_SHAPE = [100, 141]
HR_MEDIUM_SHAPE = [111, 152, 194]
HR_HIGH_SHAPE = [152, 216]

OP_LOW_SHAPE = [1.0, 2.0]
OP_RISK_SHAPE = [1.5, 2.8, 4.2]
OP_TERRIBLE_SHAPE = [2.55, 4]

SC_LOW_SHAPE = [190, 200]
SC_NORMAL_SHAPE = [190, 200, 240, 250]
SC_HIGH_SHAPE = [240, 250]

#Age Fuzzy Sets (age)
age_space = np.linspace(0, 100, 401)

age = LinguisticVariable("age", "Years", age_space, {
    "young":   lambda t: trapezoidal_mf(t, AGE_YOUNG_SHAPE),
    "middle":  lambda t: trapezoidal_mf(t, AGE_MIDDLE_SHAPE),
    "old":     lambda t: trapezoidal_mf(t, AGE_OLD_SHAPE),
    "veryold": lambda t: right_shoulder_trapezoidal_mf(t, AGE_VERYOLD_SHAPE)
})

#Blood Pressure Fuzzy Sets (trestbps)
bp_space = np.linspace(80, 220, 401)

blood_pressure = LinguisticVariable("blood_pressure", "mm Hg", bp_space, {
    "normal":   lambda t: trapezoidal_mf(t, BP_NORMAL_SHAPE),
    "high":     lambda t: trapezoidal_mf(t, BP_HIGH_SHAPE),
    "veryhigh": lambda t: right_shoulder_trapezoidal_mf(t, BP_VERYHIGH_SHAPE)
})

#Heart Rate Sets (thalach)
hr_space = np.linspace(60, 220, 401)

heart_rate = LinguisticVariable("heart_rate", "bpm", hr_space, {
    "low":    lambda t: left_shoulder_trapezoidal_mf(t, HR_LOW_SHAPE),
    "medium": lambda t: triangle_mf(t, HR_MEDIUM_SHAPE),
    "high":   lambda t: right_shoulder_trapezoidal_mf(t, HR_HIGH_SHAPE)
})

#Old Peak Sets (oldpeak)
op_space = np.linspace(0, 6.5, 401)

old_peak = LinguisticVariable("old_peak", "mm", op_space, {
    "low":      lambda t: left_shoulder_trapezoidal_mf(t, OP_LOW_SHAPE),
    "risk":     lambda t: triangle_mf(t, OP_RISK_SHAPE),
    "terrible": lambda t: right_shoulder_trapezoidal_mf(t, OP_TERRIBLE_SHAPE)
})

#Serum Cholesterol Sets (chol)
sc_space = np.linspace(180, 260, 401)

serum_cholesterol = LinguisticVariable("serum_cholesterol", "mg/dl", sc_space, {
    "desireable": lambda t: left_shoulder_trapezoidal_mf(t, SC_LOW_SHAPE),
    "borderline": lambda t: trapezoidal_mf(t, SC_NORMAL_SHAPE),
    "high":       lambda t: right_shoulder_trapezoidal_mf(t, SC_HIGH_SHAPE)
})

#combine bp + sc, and combine hr + op?
VARS = {
    #"age":      age,
    "trestbps": blood_pressure,
    "chol":     serum_cholesterol,
    #"thalach":  heart_rate,
    #"oldpeak":  old_peak,
}

# take the set names from your own definitions so they always match
INPUTS = {col: list(v.terms) for col, v in VARS.items()}

# ============================================================================
# PLUG-IN: connect your existing membership functions here
# ============================================================================
# Must return {set_name: degree_in_[0,1]} for one crisp value of one variable.
#
# Example if you built your antecedents with scikit-fuzzy:
#
#     from my_fis import age, trestbps, chol, thalach, oldpeak   # your ctrl.Antecedent objects
#     import skfuzzy as fuzz
#     _ANTS = {"age": age, "trestbps": trestbps, "chol": chol,
#              "thalach": thalach, "oldpeak": oldpeak}
#
#     def memberships(var, x):
#         ant = _ANTS[var]
#         return {name: float(fuzz.interp_membership(ant.universe, ant[name].mf, x))
#                 for name in INPUTS[var]}
#
# If you wrote your own MF functions, just call them and return the dict.

 
def memberships(var, x):
    return VARS[var].fuzzify(x)
 
 
# ============================================================================
# Below here: no editing needed
# ============================================================================
def load_data():
    df = pd.read_csv(
        CSV_PATH,
        header=0 if HAS_HEADER else None,
        names=None if HAS_HEADER else CLEVELAND_COLS,
        na_values="?",
    )
    needed = list(INPUTS) + ([TARGET_COL] if TARGET_COL else [])
    missing_cols = [c for c in needed if c not in df.columns]
    if missing_cols:
        sys.exit(f"Columns not found in CSV: {missing_cols}")
 
    before = len(df)
    df = df.dropna(subset=needed).copy()
    if len(df) < before:
        print(f"Dropped {before - len(df)} rows with missing values in used columns.")
 
    if TARGET_COL:
        if BINARIZE_TARGET:
            df[TARGET_COL] = (df[TARGET_COL] > 0).astype(int)
        else:
            df[TARGET_COL] = df[TARGET_COL].astype(int)
    return df
 
 
def check_memberships(var, x, mu):
    expected = set(INPUTS[var])
    if set(mu) != expected:
        sys.exit(f"memberships('{var}', {x}) returned sets {sorted(mu)}, "
                 f"expected {sorted(expected)}")
    return mu
 
 
def main():
    df = load_data()
    vars_ = list(INPUTS)
    grid = list(itertools.product(*(INPUTS[v] for v in vars_)))
    print(f"{len(df)} rows, {len(vars_)} inputs -> {len(grid)} possible rules")
 
    classes = sorted(df[TARGET_COL].unique()) if TARGET_COL else []
    stats = {
        combo: {"dom_count": 0, "fire_rows": 0, "fire_strength": 0.0,
                **{f"dom_class_{c}": 0 for c in classes},
                **{f"fire_class_{c}": 0.0 for c in classes}}
        for combo in grid
    }
 
    zero_rows = 0     # rows where some variable has no set >= ALPHA (coverage gap in the MFs)
    tie_rows = 0      # rows where the dominant set is a tie for some variable
 
    for _, row in df.iterrows():
        mus = [check_memberships(v, row[v], memberships(v, row[v])) for v in vars_]
        y = int(row[TARGET_COL]) if TARGET_COL else None
 
        # dominant combo
        dom = []
        for mu in mus:
            best = max(mu.values())
            winners = [k for k, d in mu.items() if d == best]
            if len(winners) > 1:
                tie_rows += 1
            dom.append(winners[0])
        dom = tuple(dom)
        stats[dom]["dom_count"] += 1
        if TARGET_COL:
            stats[dom][f"dom_class_{y}"] += 1
 
        # firing combos
        active = [[(k, d) for k, d in mu.items() if d >= ALPHA] for mu in mus]
        if any(len(a) == 0 for a in active):
            zero_rows += 1
            continue
        for combo in itertools.product(*active):
            names = tuple(k for k, _ in combo)
            strength = min(d for _, d in combo)
            s = stats[names]
            s["fire_rows"] += 1
            s["fire_strength"] += strength
            if TARGET_COL:
                s[f"fire_class_{y}"] += strength
 
    # build table
    records = []
    for combo in grid:
        s = stats[combo]
        rec = dict(zip(vars_, combo))
        rec.update(s)
        if TARGET_COL:
            fire_by_class = {c: s[f"fire_class_{c}"] for c in classes}
            total = sum(fire_by_class.values())
            if total > 0:
                maj = max(fire_by_class, key=fire_by_class.get)
                rec["majority_class"] = maj
                rec["purity"] = round(fire_by_class[maj] / total, 3)
            else:
                rec["majority_class"] = None
                rec["purity"] = None
        records.append(rec)
 
    out = pd.DataFrame(records)
    out["fire_strength"] = out["fire_strength"].round(3)
    if TARGET_COL:
        out["majority_class"] = out["majority_class"].astype("Int64")
    for c in classes:
        out[f"fire_class_{c}"] = out[f"fire_class_{c}"].round(3)
    out = out.sort_values(["fire_strength", "dom_count"], ascending=False)
    out.to_csv(OUT_PATH, index=False)
 
    # summary
    dom_used = (out["dom_count"] > 0).sum()
    fire_used = (out["fire_rows"] > 0).sum()
    print(f"\nCombos that are some row's dominant combo : {dom_used} / {len(grid)}")
    print(f"Combos that fire at all (alpha={ALPHA})     : {fire_used} / {len(grid)}")
    print(f"Combos never touched                       : {len(grid) - fire_used}")
    if zero_rows:
        print(f"WARNING: {zero_rows} rows had a variable with no set >= alpha "
              f"(gap in your membership functions or alpha too high).")
    if tie_rows:
        print(f"Note: {tie_rows} dominant-set ties (first set in INPUTS order was used).")
 
    # cumulative coverage: how many rules cover X% of total firing strength
    total_strength = out["fire_strength"].sum()
    if total_strength > 0:
        cum = out["fire_strength"].cumsum() / total_strength
        for pct in (0.8, 0.9, 0.95, 0.99):
            n = int((cum < pct).sum()) + 1
            print(f"  top {n:>4} rules cover {int(pct*100)}% of total firing strength")
 
    print(f"\nTop 15 combos by firing strength:")
    show = vars_ + ["dom_count", "fire_rows", "fire_strength"]
    if TARGET_COL:
        show += ["majority_class", "purity"]
    print(out[show].head(15).to_string(index=False))
    print(f"\nFull table written to {OUT_PATH}")
 
 
if __name__ == "__main__":
    main()

