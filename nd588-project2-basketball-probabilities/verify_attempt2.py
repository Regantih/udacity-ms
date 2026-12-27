#!/usr/bin/env python3
"""Verify nd588 Project 2 Attempt 2 probabilities from the shot dataset."""
from math import comb
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parent
df = pd.read_csv(ROOT / "stephen_curry_shots_2023.csv")

N = len(df)
makes = int(df["result"].sum())
n3 = int((df["shot_type"] == 3).sum())
n2 = int((df["shot_type"] == 2).sum())
leading = df["lead"] == True
n_lead = int(leading.sum())

p_make = makes / N
p_three_share = n3 / N

lead_by_type = pd.crosstab(df["shot_type"], df["lead"], margins=True)
lead_by_type_norm = pd.crosstab(df["shot_type"], df["lead"], normalize="index")
result_by_type = pd.crosstab(df["shot_type"], df["result"], margins=True)
result_by_lead = pd.crosstab(df["lead"], df["result"], margins=True)

lead_3 = int(((df["shot_type"] == 3) & leading).sum())
lead_2 = int(((df["shot_type"] == 2) & leading).sum())
make_3 = int(((df["shot_type"] == 3) & df["result"]).sum())
make_2 = int(((df["shot_type"] == 2) & df["result"]).sum())
make_leading = int((leading & df["result"]).sum())
not_leading = N - n_lead
make_trailing = int((~leading & df["result"]).sum())

b_3_of_4 = comb(4, 3) * (p_make ** 3) * ((1 - p_make) ** 1)
b_4_of_5_threes = comb(5, 4) * (p_three_share ** 4) * ((1 - p_three_share) ** 1)
three_in_a_row = p_make ** 3

rim = df[df["distance_ft"] <= 5]
deep = df[df["distance_ft"] >= 29]

score_lead = df["player_team_score"] > df["opponent_team_score"]
assert bool((score_lead == df["lead"]).all()), "lead flag does not match scoreboard lead"

checks = {
    "n_shots": N,
    "makes": makes,
    "p_make": p_make,
    "n_3pt": n3,
    "n_2pt": n2,
    "p_three_share": p_three_share,
    "n_leading": n_lead,
    "p_leading": n_lead / N,
    "make_given_leading_count": make_leading,
    "p_make_given_leading": make_leading / n_lead,
    "p_make_given_trailing_or_tied": make_trailing / not_leading,
    "exactly_3_makes_in_next_4": {
        "n": 4,
        "k": 3,
        "p": p_make,
        "choose": comb(4, 3),
        "probability": b_3_of_4,
        "three_in_a_row": three_in_a_row,
    },
    "exactly_4_threes_in_next_5": {
        "n": 5,
        "k": 4,
        "success": "shot is a three-pointer, not a make",
        "p": p_three_share,
        "choose": comb(5, 4),
        "probability": b_4_of_5_threes,
    },
    "p_make_given_3pt": {"num": make_3, "den": n3, "probability": make_3 / n3},
    "p_make_given_2pt": {"num": make_2, "den": n2, "probability": make_2 / n2},
    "p_lead_given_3pt": {"num": lead_3, "den": n3, "probability": lead_3 / n3},
    "p_lead_given_2pt": {"num": lead_2, "den": n2, "probability": lead_2 / n2},
    "crosstab_shot_type_by_lead_counts": lead_by_type.to_dict(),
    "crosstab_shot_type_by_lead_normalize_index": lead_by_type_norm.round(6).to_dict(),
    "rim_0_5_fg": float(rim["result"].mean()),
    "rim_0_5_n": int(len(rim)),
    "deep_29_plus_fg": float(deep["result"].mean()),
    "deep_29_plus_n": int(len(deep)),
    "bayes_leading_given_make": (make_leading / n_lead) * (n_lead / N) / p_make,
    "bayes_from_displayed_percents": (0.5471 * 0.5035) / 0.4902,
}

# Cross-checks against the Attempt 1 deck
assert N == 1434
assert makes == 703
assert n3 == 786 and n2 == 648
assert n_lead == 722
assert round(n_lead / N * 100, 2) == 50.35
assert make_leading == 395
assert round(make_leading / n_lead * 100, 2) == 54.71
assert make_3 == 329 and make_2 == 374
assert round(make_3 / n3 * 100, 2) == 41.86
assert round(make_2 / n2 * 100, 2) == 57.72
assert lead_3 == 388 and lead_2 == 334
assert int(lead_by_type.loc[3, True]) == 388
assert int(lead_by_type.loc[2, True]) == 334
assert int(lead_by_type.loc[3, "All"]) == 786
assert int(lead_by_type.loc[2, "All"]) == 648
assert abs(lead_by_type_norm.loc[3, True] - lead_3 / n3) < 1e-12
assert abs(lead_by_type_norm.loc[2, True] - lead_2 / n2) < 1e-12
assert round(rim["result"].mean() * 100, 1) == 67.6
assert round(deep["result"].mean() * 100, 1) == 36.4

print("=== shot_type x lead counts ===")
print(lead_by_type.to_string())
print("\n=== shot_type x lead, normalize='index' ===")
print(lead_by_type_norm.to_string())
print("\n=== shot_type x result ===")
print(result_by_type.to_string())
print("\n=== lead x result ===")
print(result_by_lead.to_string())
print()
print(f"P(Make) = {makes}/{N} = {p_make:.6f} ({p_make*100:.2f}%)")
print(f"P(3-pt share) = {n3}/{N} = {p_three_share:.6f} ({p_three_share*100:.2f}%)")
print(f"P(Leading) = {n_lead}/{N} = {n_lead/N:.6f} ({n_lead/N*100:.2f}%)")
print(f"P(Make | Leading) = {make_leading}/{n_lead} = {make_leading/n_lead:.6f} ({make_leading/n_lead*100:.2f}%)")
print(f"P(Make | Trailing/Tied) = {make_trailing}/{not_leading} = {make_trailing/not_leading:.6f} ({make_trailing/not_leading*100:.2f}%)")
print()
print("Exactly 3 makes in the next 4 shots")
print(f"  n=4, k=3, p={p_make:.6f}")
print(f"  C(4,3) * p^3 * (1-p)^1 = {comb(4,3)} * {p_make:.6f}^3 * {(1-p_make):.6f} = {b_3_of_4:.6f} ({b_3_of_4*100:.2f}%)")
print(f"  3 in a row = p^3 = {three_in_a_row:.6f} ({three_in_a_row*100:.2f}%)")
print("Exactly 4 three-pointers in the next 5 shots")
print(f"  success = three-pointer attempt, n=5, k=4, p={p_three_share:.6f}")
print(f"  C(5,4) * p^4 * (1-p)^1 = {comb(5,4)} * {p_three_share:.6f}^4 * {(1-p_three_share):.6f} = {b_4_of_5_threes:.6f} ({b_4_of_5_threes*100:.2f}%)")
print()
print(f"P(Make | 3-pointer) = {make_3}/{n3} = {make_3/n3:.6f} ({make_3/n3*100:.2f}%)")
print(f"P(Make | 2-pointer) = {make_2}/{n2} = {make_2/n2:.6f} ({make_2/n2*100:.2f}%)")
print(f"P(Lead | 3-pointer) = {lead_3}/{n3} = {lead_3/n3:.6f} ({lead_3/n3*100:.2f}%)")
print(f"P(Lead | 2-pointer) = {lead_2}/{n2} = {lead_2/n2:.6f} ({lead_2/n2*100:.2f}%)")
print(f"Rim 0-5 ft FG% = {rim['result'].mean()*100:.1f}% (n={len(rim)})")
print(f"Deep 29+ ft FG% = {deep['result'].mean()*100:.1f}% (n={len(deep)})")
print(f"Bayes P(Leading | Make) exact = {checks['bayes_leading_given_make']:.6f} ({checks['bayes_leading_given_make']*100:.2f}%)")
print(f"Bayes from displayed percents = {checks['bayes_from_displayed_percents']:.6f} ({checks['bayes_from_displayed_percents']*100:.2f}%)")
print("ALL CHECKS PASSED")

out = ROOT / "attempt2_verification.json"
# json cannot use bool keys reliably after dict(); convert
def conv(o):
    if isinstance(o, dict):
        return {str(k): conv(v) for k, v in o.items()}
    if isinstance(o, float):
        return o
    return o
out.write_text(json.dumps(conv(checks), indent=2))
print("Wrote", out)
