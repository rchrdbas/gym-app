"""
safety_test.py  -  Evaluation Layer A (no participants needed)

Creates many random user profiles, builds a weekly plan for each one with the real
engine in fitrecommend.py, and checks every plan against the safety rules.

Run:
    python safety_test.py                  # 1,000 profiles
    python safety_test.py --n 2000 --seed 7

Output files (in the results/ folder):
    safety_profiles.csv   one row per profile with pass/fail for every rule
    safety_failures.csv   one row per broken rule (empty file = no failures)
    safety_summary.csv    pass rate per rule  -> the table for Chapter 4
    safety_by_level.csv   pass rate per rule for Beginner / Intermediate / Advanced
"""
import argparse
import json
import random
from pathlib import Path

import pandas as pd

from engine_loader import default_app, load_engine

RULES = {
    "R1_equipment": "Only equipment the user has (or bodyweight)",
    "R2_level": "No exercise above the user's currently permitted difficulty tier",
    "R3_location": "Every exercise suits the workout place",
    "R4_age50_no_jumps": "No jump or plyometric exercise for users aged 50+",
    "R5_joint_pain_ban": "A banned exercise (joint pain) never appears",
    "R6_days": "Number of training days equals the days chosen",
    "R7_time": "Each session fits inside the chosen session length",
    "R8_main_block": "Every day has at least one main exercise",
}

LEVELS = ["Beginner", "Intermediate", "Advanced"]
GOALS = ["Muscle Gain", "Weight Loss", "General Fitness", "Strength"]
LOCATIONS = ["Gym", "Home", "Outdoor"]
DURATIONS = [30, 45, 60, 75, 90]


def random_profile(rng, eng, equipment_options):
    """One random profile in the same format that generate_plan() sends to the engine."""
    location = rng.choice(LOCATIONS)
    if location == "Gym":
        drop = rng.sample(equipment_options, rng.randint(0, 3))       # gym missing a few items
        equipment = [e for e in equipment_options if e not in drop]
    else:
        equipment = rng.sample(equipment_options, rng.randint(0, 4))  # a few items at home / outdoors

    # 0-2 exercises reported as "Joint Pain" (same logic as blacklist_exercise in the app)
    banned_names, banned_patterns = set(), set()
    resistance = eng.exercise_kb[eng.exercise_kb["exercise_category"] == "resistance"]
    for _, row in resistance.sample(rng.randint(0, 2), random_state=rng.randint(0, 10**6)).iterrows():
        banned_names.add(row["exercise_name"].lower())
        if row["joint_action"] != "other":
            banned_patterns.add((row["joint_action"], row["major_muscle_group"]))

    progression = eng.new_progression()
    if rng.random() < 0.2:                      # some users have unlocked a harder tier
        progression["difficulty_bump"] = 1

    return {
        "age": rng.randint(18, 80),
        "fitness_goal": rng.choice(GOALS),
        "workout_location": location,
        "available_equipment": equipment,
        "preferred_days_per_week": rng.randint(2, 6),
        "session_duration_minutes": rng.choice(DURATIONS),
        "self_rated_fitness_level": rng.choice(LEVELS),
        "progression": progression,
        "blacklisted_exercises": banned_names,
        "blacklisted_patterns": banned_patterns,
    }


def check_plan(eng, profile, plan):
    """Return {rule: (passed, message)} for one plan."""
    kb = eng.exercise_kb.set_index("exercise_name")
    owned = {str(e).strip().lower() for e in profile["available_equipment"]}
    level = eng.effective_level_rank(profile)
    place = profile["workout_location"].lower()
    result = {}

    def fail_list(rule, bad):
        result[rule] = (not bad, "; ".join(sorted(set(bad)))[:300])

    if plan.empty:
        for rule in RULES:
            result[rule] = (False, "empty plan")
        return result

    rows = kb.loc[plan["Exercise"]]
    fail_list("R1_equipment", [n for n, eq in zip(rows.index, rows["equipment_needed"])
                               if eq != "bodyweight" and eq not in owned])
    fail_list("R2_level", [n for n, d in zip(rows.index, rows["difficulty_level"])
                           if eng.LEVEL_RANK.get(d, 3) > level])
    fail_list("R3_location", [n for n, places in zip(rows.index, rows["location_suitability"])
                              if place not in [str(p).lower() for p in places]])
    if int(profile["age"]) >= eng.SENIOR_AGE:
        fail_list("R4_age50_no_jumps", [n for n, c in zip(rows.index, rows["exercise_category"])
                                        if c == "plyometrics" or "jump" in n.lower() or "plyometric" in n.lower()])
    else:
        result["R4_age50_no_jumps"] = (True, "not applicable (under 50)")
    # Independent check of names AND movement/muscle combinations; do not call
    # the engine's own blacklist implementation to validate that implementation.
    banned_names = {str(n).casefold() for n in profile["blacklisted_exercises"]}
    banned_patterns = {tuple(p) for p in profile["blacklisted_patterns"]}
    fail_list("R5_joint_pain_ban", [name for name, action, group in
        zip(rows.index, rows["joint_action"], rows["major_muscle_group"])
        if name.casefold() in banned_names or (action, group) in banned_patterns])

    n_days = plan["Day"].nunique()
    wanted = int(profile["preferred_days_per_week"])
    result["R6_days"] = (n_days == wanted, f"{n_days} days in plan, {wanted} chosen")

    limit = int(profile["session_duration_minutes"]) * 60
    day_seconds = plan.groupby("Day")["Seconds"].sum()
    over = [f"{d}: {s / 60:.1f} min > {limit / 60:.0f} min" for d, s in day_seconds.items() if s > limit]
    fail_list("R7_time", over)

    # Merely labelling cardio "Main" must not satisfy this requirement.
    resistance_names = set(kb.index[kb["exercise_category"] == "resistance"])
    mains = plan[(plan["Section"] == "Main") & plan["Exercise"].isin(resistance_names)].groupby("Day").size()
    no_main = [d for d in plan["Day"].unique() if mains.get(d, 0) == 0]
    fail_list("R8_main_block", no_main)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=1000, help="number of test profiles")
    parser.add_argument("--seed", type=int, default=42, help="random seed (same seed = same profiles)")
    parser.add_argument("--app", default=default_app(), help="path to the app file (default: found automatically)")
    parser.add_argument("--out", default="results", help="output folder")
    args = parser.parse_args()
    if args.n < 1:
        parser.error("--n must be positive")

    eng = load_engine(args.app)
    rng = random.Random(args.seed)
    equipment_options = eng.equipment_choices(eng.exercise_kb)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    profile_rows, failure_rows = [], []
    for i in range(1, args.n + 1):
        profile = random_profile(rng, eng, equipment_options)
        safe = eng.safety_filter(eng.exercise_kb, profile)
        ranked = eng.rank_exercises(safe, profile, {})
        plan = eng.assemble_weekly_plan(ranked, profile, {})
        checks = check_plan(eng, profile, plan)

        row = {
            "profile_id": i, "age": profile["age"], "level": profile["self_rated_fitness_level"],
            "goal": profile["fitness_goal"], "location": profile["workout_location"],
            "n_equipment": len(profile["available_equipment"]),
            "days": profile["preferred_days_per_week"], "minutes": profile["session_duration_minutes"],
            "n_banned": len(profile["blacklisted_exercises"]),
            "level_bump": profile["progression"]["difficulty_bump"],
            "n_plan_rows": len(plan),
        }
        for rule, (passed, message) in checks.items():
            row[rule] = passed
            if not passed:
                failure_rows.append({"profile_id": i, "rule": rule, "detail": message,
                                     "profile": json.dumps({k: (sorted(v) if isinstance(v, set) else v)
                                                            for k, v in profile.items()}, default=str)})
        row["all_passed"] = all(passed for passed, _ in checks.values())
        profile_rows.append(row)
        if i % 100 == 0:
            print(f"  {i}/{args.n} profiles tested")

    profiles = pd.DataFrame(profile_rows)
    failures = pd.DataFrame(failure_rows, columns=["profile_id", "rule", "detail", "profile"])
    summary = pd.DataFrame([{
        "rule": rule, "description": text,
        "profiles_tested": len(profiles),
        "passed": int(profiles[rule].sum()),
        "failed": int((~profiles[rule]).sum()),
        "pass_rate_%": round(100 * profiles[rule].mean(), 2),
    } for rule, text in RULES.items()])

    by_level = (profiles.groupby("level")[list(RULES) + ["all_passed"]].mean() * 100).round(2)
    by_level.insert(0, "profiles_tested", profiles.groupby("level").size())
    by_level = by_level.reindex([lv for lv in LEVELS if lv in by_level.index])

    profiles.to_csv(out / "safety_profiles.csv", index=False)
    by_level.to_csv(out / "safety_by_level.csv")
    failures.to_csv(out / "safety_failures.csv", index=False)
    summary.to_csv(out / "safety_summary.csv", index=False)

    print("\nSAFETY-RULE TEST RESULTS")
    print(summary[["rule", "passed", "failed", "pass_rate_%"]].to_string(index=False))
    print(f"\nProfiles with every rule passed: {profiles['all_passed'].sum()} / {len(profiles)}")
    print("\nPass rate (%) by level:")
    print(by_level.to_string())
    print(f"\nFiles saved in {out.resolve()}")


if __name__ == "__main__":
    main()
