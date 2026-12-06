"""Generate data/messy_data.csv: a test dataset with known, planted data quality issues.

Every issue is planted at a fixed row so the expected cleaning outcome is known.
Run:  poetry run python scripts/make_messy_data.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
N_BASE = 80
OUT = Path(__file__).resolve().parent.parent / "data" / "messy_data.csv"

FIRST = ["Anna", "Ben", "Clara", "David", "Elena", "Felix", "Greta", "Hugo", "Isla", "Jonas",
         "Karin", "Lars", "Maja", "Nils", "Olga", "Per", "Rosa", "Sven", "Tove", "Ulf"]
LAST = ["Berg", "Lind", "Holm", "Ek", "Strand", "Dahl", "Sjoberg", "Wall", "Nyman", "Falk"]
DEPTS = ["Sales", "Marketing", "IT", "HR", "Finance"]
CITIES = ["Stockholm", "Gothenburg", "Malmo", "Uppsala", "Lund"]


def build_clean(rng: np.random.Generator) -> pd.DataFrame:
    """A plausible, clean employee table to plant issues into."""
    age = rng.integers(23, 62, N_BASE)
    experience = np.array([rng.integers(0, a - 21) for a in age])
    salary = (35000 + experience * 1800 + rng.normal(0, 4000, N_BASE)).round(-2)
    hire = pd.Timestamp("2024-06-01") - pd.to_timedelta(
        [rng.integers(0, max(1, e) * 365 + 1) for e in experience], unit="D")
    names = [f"{FIRST[i % 20]} {LAST[(i * 7 + i // 20) % 10]}" for i in range(N_BASE)]  # all unique
    return pd.DataFrame({
        "employee_id": [f"EMP-{i + 1:03d}" for i in range(N_BASE)],
        "name": names,
        "age": age.astype(object),
        "department": rng.choice(DEPTS, N_BASE),
        "salary": salary.astype(object),
        "experience_years": experience.astype(object),
        "hire_date": hire.strftime("%Y-%m-%d").astype(object),
        "is_remote": rng.choice(["Yes", "No"], N_BASE).astype(object),
        "city": rng.choice(CITIES, N_BASE).astype(object),
        "performance_score": rng.uniform(2.0, 5.0, N_BASE).round(1).astype(object),
        "bonus": (salary * rng.uniform(0.02, 0.12, N_BASE)).round(-1).astype(object),
        "notes": [None] * N_BASE,
    })


def plant_issues(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    # --- Type standardization: salary stored as text in mixed formats ---
    for i in range(0, N_BASE, 4):
        df.at[i, "salary"] = f"${float(df.at[i, 'salary']):,.0f}"        # "$52,300"
    for i in range(2, N_BASE, 8):  # never a multiple of 4, so no overlap with "$" rows
        df.at[i, "salary"] = f"{float(df.at[i, 'salary']):,.0f}"         # "52,300"

    # --- Dates in mixed formats (day > 12 where slashes, so unambiguous) ---
    for i in range(1, N_BASE, 5):
        d = pd.Timestamp(df.at[i, "hire_date"]).replace(day=20)
        df.at[i, "hire_date"] = d.strftime("%m/%d/%Y")                   # "03/20/2021"
    for i in range(3, N_BASE, 7):
        df.at[i, "hire_date"] = pd.Timestamp(df.at[i, "hire_date"]).strftime("%d %b %Y")

    # --- Boolean variants ---
    variants = {"Yes": ["Y", "yes", "TRUE", "1"], "No": ["N", "no", "false", "0"]}
    for i in range(0, N_BASE, 3):
        df.at[i, "is_remote"] = rng.choice(variants[df.at[i, "is_remote"]])

    # --- Text inconsistency: casing / whitespace / synonyms in categories ---
    dept_variants = {5: "sales", 11: " Sales ", 17: "SALES", 23: "it", 29: "I.T.",
                     35: "Human Resources", 41: "hr ", 47: "marketing", 53: "Mktg"}
    for i, v in dept_variants.items():
        df.at[i, "department"] = v
    for i in (8, 19, 33, 61):
        df.at[i, "city"] = f"  {str(df.at[i, 'city']).lower()} "
    for i in (14, 44):
        df.at[i, "name"] = f" {df.at[i, 'name'].upper()}  "

    # --- Outliers (plausible-but-extreme, a human should decide) ---
    df.at[12, "salary"] = 950000          # executive? data entry error?
    df.at[38, "salary"] = 1200
    df.at[57, "performance_score"] = 48.0  # likely 4.8 with a missing decimal

    # --- Impossible values (domain rules, not statistics) ---
    df.at[7, "age"] = -4
    df.at[26, "age"] = 212
    df.at[31, "experience_years"] = 55    # more experience than age - 14
    df.at[49, "experience_years"] = -2

    # --- Missing values: light, medium, sparse ---
    for i in (4, 21, 52):
        df.at[i, "age"] = None                                # ~4%
    for i in (9, 27, 46, 66, 73):
        df.at[i, "salary"] = None                             # ~6%
    for i in rng.choice(N_BASE, 16, replace=False):
        df.at[i, "performance_score"] = None                  # ~20%: impute + flag
    for i in rng.choice(N_BASE, 40, replace=False):
        df.at[i, "bonus"] = None                              # ~50%: must DROP (>40% rule)
    for i in (2, 15, 60):
        df.at[i, "notes"] = "check contract"                  # ~96%: must DROP
    df.at[18, "city"] = "unknown"                             # placeholder tokens pandas
    df.at[64, "city"] = "-"                                   # does NOT read as NaN

    # --- Trap: same name, different person (must NOT be deduplicated) ---
    df.at[70, "name"] = df.at[30, "name"]

    # --- Duplicates: 2 exact, 2 near (differ only by case / whitespace) ---
    exact = df.loc[[10, 40]].copy()
    near = df.loc[[20, 50]].copy()
    near["name"] = near["name"].str.lower() + " "
    near["department"] = near["department"].str.upper()
    df = pd.concat([df, exact, near], ignore_index=True)

    return df.sample(frac=1, random_state=SEED).reset_index(drop=True)


def main():
    rng = np.random.default_rng(SEED)
    df = plant_issues(build_clean(rng), rng)
    df.to_csv(OUT, index=False)
    print(f"Wrote {OUT} with shape {df.shape}")


if __name__ == "__main__":
    main()
