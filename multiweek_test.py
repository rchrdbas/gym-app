"""
multiweek_test.py  -  Evaluation Layer D (no participants needed)

safety_test.py only checks the FIRST plan. This script simulates several weeks of use
for many random users, using the same functions as the app's feedback page:
it rates every session (Too Easy / Perfect / Too Hard), flags exercises as Too Heavy,
Cardiovascularly Exhausting or Joint Pain, types reps and weights, and finishes each week.
After every change of the plan it checks all the rules again.

Run:
    python multiweek_test.py --app "fitrecommend (1).py"                 # 1,000 users x 4 weeks
    python multiweek_test.py --app "fitrecommend (1).py" --n 200 --weeks 6 --seed 7

Rules R1-R8 are the same as in safety_test.py. New rules (checked from week 2):
    M1  Nonempty next plan; no Too Heavy exercise remains in its main block
    M2  Nonempty next plan; main exercises stay unless flagged, banned or swapped (tier rebuilds exempt)
    M3  Progression moves the right way (Too Hard = no increase, otherwise reps or weight go up)
    M4  Progression values stay inside their limits
    M5  The app never crashes while the feedback is processed

Output (results/ folder):
    multiweek_summary.csv        pass rate per rule (table for Chapter 4)
    multiweek_failures.csv       one row per broken rule
    multiweek_by_level.csv       share of users with no failure, per level
    multiweek_progression.csv    average progression state per week (shows the plan adapts)
"""
import argparse
import copy
import json
import random
from pathlib import Path

import pandas as pd

from engine_loader import default_app, load_engine
from safety_test import RULES as SINGLE_RULES, check_plan

NEW_RULES = {
    "M1_too_heavy_replaced": "Too Heavy exercise is not in next week's main block",
    "M2_plan_stable": "Main exercises stay the same unless flagged, banned or swapped",
    "M3_progression_direction": "Too Hard = no increase; otherwise reps or weight go up",
    "M4_progression_limits": "Reps, weight stage and difficulty tier stay inside their limits",
    "M5_no_crash": "Feedback is processed without an error",
}
ALL_RULES = {**SINGLE_RULES, **NEW_RULES}

LEVELS = ["Beginner", "Intermediate", "Advanced"]
GOALS = ["Muscle Gain", "Weight Loss", "General Fitness", "Strength"]
LOCATIONS = ["Gym", "Home", "Outdoor"]
DURATIONS = [30, 45, 60, 75, 90]
# chance of (Too Easy, Perfect, Too Hard) for the user's sessions
RATING_STYLES = [(0.6, 0.3, 0.1), (0.1, 0.8, 0.1), (0.1, 0.3, 0.6), (1 / 3, 1 / 3, 1 / 3)]


def random_ui_profile(rng, equipment_options):
    """A random profile in the format of st.session_state.profile (what the profile page saves)."""
    location = rng.choice(LOCATIONS)
    if location == "Gym":
        drop = rng.sample(equipment_options, rng.randint(0, 3))
        equipment = [e for e in equipment_options if e not in drop]
    else:
        equipment = rng.sample(equipment_options, rng.randint(0, 4))
    has_db = any(e.lower() == "dumbbells" for e in equipment)
    return {
        "age": rng.randint(18, 80), "level": rng.choice(LEVELS), "goal": rng.choice(GOALS),
        "location": location, "equipment": equipment,
        "days": rng.randint(2, 6), "duration": rng.choice(DURATIONS),
        "limited_dumbbell_weight": bool(has_db and rng.random() < 0.3),
        "max_dumbbell_kg": float(rng.choice([6, 8, 10, 12, 16])),
    }


def reset_state(eng, ui_profile):
    ss = eng.st.session_state
    ss.clear()
    for key, value in eng._defaults.items():
        ss[key] = copy.deepcopy(value)
    ss["progression"] = eng.new_progression()
    ss["profile"] = dict(ui_profile)


def main_names(plan):
    out = {}
    if plan is None or plan.empty:
        return out
    for day, group in plan[plan["Section"] == "Main"].groupby("Day"):
        out[day] = list(group["Exercise"])
    return out


def snapshot(prog):
    return {k: prog[k] for k in ("reps_bump", "bodyweight_reps", "weight_stage", "difficulty_bump")}


def simulate_user(eng, rng, user_id, weeks):
    """Returns (checks, details, progression_rows). checks = list of (stage, {rule: (ok, msg)})."""
    ui = random_ui_profile(rng, eng.equipment_choices(eng.exercise_kb))
    reset_state(eng, ui)
    ss = eng.st.session_state
    style = rng.choice(RATING_STYLES)
    level_rank = eng.LEVEL_RANK[ui["level"].lower()]
    goal = eng.goal_key(ui["goal"].lower().replace(" ", "_"))
    low, top_weighted, top_bw = eng.rep_limits(goal, level_rank)

    records, prog_rows = [], []

    def record(stage, plan, only_days=None):
        profile = eng._backend_profile()
        if only_days is not None:                      # rated days of this week keep old exercises
            plan = plan[plan["Day"].isin(only_days)]
            if plan.empty:                             # every day already rated: nothing left to check
                return
        checks = check_plan(eng, profile, plan)
        if only_days is not None:                      # days are not complete here
            checks.pop("R6_days", None)
        records.append((stage, checks))

    try:
        ss["weekly_plan"] = eng.generate_plan()
        record("week 1 start", ss["weekly_plan"])
    except Exception as error:
        return ui, records, prog_rows, f"initial plan: {type(error).__name__}: {error}"
    if ss["weekly_plan"].empty:
        return ui, records, prog_rows, None  # infeasible, not a runtime crash

    crash = None
    for week in range(1, weeks + 1):
        plan = ss["weekly_plan"]
        if plan.empty:
            break  # infeasible plan, not a runtime crash; coverage reported separately
        days = list(dict.fromkeys(plan["Day"]))
        prev_main = main_names(plan)
        prog_before = snapshot(ss["progression"])
        swaps_before = dict(ss["progression"].get("exercise_swaps") or {})
        ratings = []
        try:
            for day in days:
                plan_df = ss["weekly_plan"]
                if day not in set(plan_df["Day"]):
                    continue
                difficulty = rng.choices(["Too Easy", "Perfect", "Too Hard"], weights=style)[0]
                ratings.append(difficulty)
                main_today = plan_df[(plan_df["Day"] == day) & (plan_df["Section"] == "Main")].reset_index(drop=True)
                today = list(dict.fromkeys(plan_df[plan_df["Day"] == day]["Exercise"]))

                ss["week_feedback"][day] = difficulty
                for name in today:
                    if rng.random() < 0.08:
                        eng.record_tag(name, eng.TAG_TOO_HEAVY)
                    if rng.random() < 0.06:
                        eng.record_tag(name, eng.TAG_EXHAUSTING)

                profile = ss["profile"]
                prog = ss["progression"]
                for _, m_row in main_today.iterrows():
                    name, equipment = m_row["Exercise"], m_row["Equipment"]
                    kg = None
                    if eng.is_weighted(equipment):
                        kg = float(rng.choice([2.5, 5, 7.5, 10, 12.5, 15, 20, 30]))
                        if ui["limited_dumbbell_weight"] and eng.is_dumbbell_equipment(equipment):
                            kg = min(kg, ui["max_dumbbell_kg"])
                        eng.save_weight(name, kg)
                    rec = eng.parse_prescribed_reps(m_row["Reps"])
                    if rec is None:
                        continue
                    done = rec + (rng.randint(1, 4) if rng.random() < 0.4 else (-1 if rng.random() < 0.1 else 0))
                    done = max(1, done)
                    ss["actual_reps"][name] = done
                    limited = bool(profile.get("limited_dumbbell_weight", False))
                    at_cap = (kg is None) or (float(kg) >= float(profile.get("max_dumbbell_kg", 10.0)) - 0.01)
                    is_db = eng.is_dumbbell_equipment(equipment)
                    if is_db and limited and at_cap and kg is not None:
                        eng.update_fixed_dumbbell_exercise(prog=prog, exercise_name=name, recommended_reps=rec,
                                                           actual_reps=int(done), day_difficulty=difficulty,
                                                           profile=profile)

                joint = [n for n in today if rng.random() < 0.03]
                for name in joint:
                    eng.blacklist_exercise(name)
                if joint:
                    new_plan, _ = eng.purge_blacklisted(plan_df, set(ss["week_feedback"]))
                    ss["weekly_plan"] = new_plan
                    unrated = set(new_plan["Day"]) - set(ss["week_feedback"])
                    record(f"week {week} after joint pain ({day})", new_plan, only_days=unrated)

                if len(ss["week_feedback"]) >= plan_df["Day"].nunique():
                    too_heavy_before = {n for n, t in ss["feedback"].items() if t.get(eng.TAG_TOO_HEAVY, 0) > 0}
                    banned_names = set(ss["blacklisted_exercises"])
                    banned_patterns = set(ss["blacklisted_patterns"])
                    main_before_finish = main_names(ss["weekly_plan"])
                    ratings_now = list(ss["week_feedback"].values())
                    snap_before = snapshot(ss["progression"])
                    swaps_now = dict(ss["progression"].get("exercise_swaps") or {})
                    eng.finish_week()
                    snap_after = snapshot(ss["progression"])
                    new_plan = ss["weekly_plan"]
                    checks = None
                    swaps_now.update(ss["progression"].get("exercise_swaps") or {})
                    if not new_plan.empty:
                        checks = check_plan(eng, eng._backend_profile(), new_plan)
                        new_main = main_names(new_plan)
                        # M1
                        bad = sorted({e for d in new_main.values() for e in d if e in too_heavy_before})
                        checks["M1_too_heavy_replaced"] = (not bad, "; ".join(bad)[:300])
                        # M2 (only when the tier did not change, because then the plan is rebuilt on purpose)
                        if snap_after["difficulty_bump"] == snap_before["difficulty_bump"]:
                            dropped = []
                            kb = eng.exercise_kb.set_index("exercise_name")
                            for d, names in main_before_finish.items():
                                for e in names:
                                    if e in new_main.get(d, []):
                                        continue
                                    flagged = e in too_heavy_before or e.lower() in banned_names or e in swaps_now
                                    row = kb.loc[e] if e in kb.index else None
                                    patt = row is not None and (row["joint_action"], row["major_muscle_group"]) in banned_patterns
                                    if not (flagged or patt):
                                        dropped.append(f"{d}: {e}")
                            checks["M2_plan_stable"] = (not dropped, "; ".join(dropped)[:300])
                        else:
                            checks["M2_plan_stable"] = (True, "tier changed, plan rebuilt")
                    else:
                        # An empty plan fails availability checks and the substitution/stability
                        # outcome; do not imply successful adaptation just because no rows exist.
                        checks = {r: (False, "empty plan after finish_week") for r in SINGLE_RULES}
                        checks["M1_too_heavy_replaced"] = (False, "empty plan after finish_week")
                        checks["M2_plan_stable"] = (False, "empty plan after finish_week")
                    # M3
                    if ratings_now:
                        sum_b = snap_before["reps_bump"] + snap_before["bodyweight_reps"]
                        sum_a = snap_after["reps_bump"] + snap_after["bodyweight_reps"]
                        if "Too Hard" in ratings_now:
                            ok = (snap_after["reps_bump"] <= snap_before["reps_bump"]
                                  and snap_after["bodyweight_reps"] <= snap_before["bodyweight_reps"]
                                  and snap_after["weight_stage"] == snap_before["weight_stage"]
                                  and snap_after["difficulty_bump"] <= snap_before["difficulty_bump"])
                            msg = f"Too Hard but reps {sum_b}->{sum_a}, tier {snap_before['difficulty_bump']}->{snap_after['difficulty_bump']}"
                        else:
                            rollover = snap_after["weight_stage"] == snap_before["weight_stage"] + 1
                            ok = (snap_after["bodyweight_reps"] >= snap_before["bodyweight_reps"]
                                  and snap_after["difficulty_bump"] >= snap_before["difficulty_bump"]
                                  and ((rollover and snap_after["reps_bump"] == 0)
                                       or (snap_after["weight_stage"] == snap_before["weight_stage"]
                                           and snap_after["reps_bump"] > snap_before["reps_bump"])))
                            msg = f"incorrect progression after {set(ratings_now)}: {snap_before} -> {snap_after}"
                        checks["M3_progression_direction"] = (ok, "" if ok else msg)
                    # M4
                    span = top_weighted - low
                    bw_span = top_bw - low
                    ok4 = (0 <= snap_after["reps_bump"] <= span and 0 <= snap_after["bodyweight_reps"] <= bw_span
                           and 0 <= snap_after["difficulty_bump"] <= eng.MAX_DIFFICULTY_BUMP
                           and snap_after["weight_stage"] >= snap_before["weight_stage"])
                    # Check per-exercise override ceilings in addition to global state.
                    states = ss["progression"].get("exercise_states") or {}
                    kb = eng.exercise_kb.set_index("exercise_name")
                    bad_overrides = []
                    for name, override in states.items():
                        if name not in kb.index:
                            bad_overrides.append(name)
                            continue
                        ceiling = eng.fixed_db_rep_ceiling(kb.loc[name, "is_compound"])
                        target = int(override.get("target_reps", 0))
                        if not low <= target <= ceiling:
                            bad_overrides.append(f"{name}: {target} outside {low}–{ceiling}")
                    ok4 = ok4 and not bad_overrides
                    checks["M4_progression_limits"] = (ok4, "" if ok4 else
                        f"{snap_after} (span {span}, bw span {bw_span}); overrides: {bad_overrides}")
                    records.append((f"week {week} finished", checks))
                    prog_rows.append({"week": week, **snap_after})
        except Exception as error:                     # M5: any crash is a failure
            crash = f"week {week}: {type(error).__name__}: {error}"
            break
    return ui, records, prog_rows, crash


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=1000, help="number of simulated users")
    parser.add_argument("--weeks", type=int, default=4, help="weeks of use per user")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--app", default=default_app(), help="path to the app file (default: found automatically)")
    parser.add_argument("--out", default="results")
    args = parser.parse_args()
    if args.n < 1 or args.weeks < 1:
        parser.error("--n and --weeks must be positive")

    eng = load_engine(args.app)
    rng = random.Random(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    user_rows, failure_rows, prog_all = [], [], []
    for uid in range(1, args.n + 1):
        # One deterministic random stream per user: earlier users' plan sizes no
        # longer change the profiles sampled for later users.
        user_rng = random.Random(rng.getrandbits(64))
        ui, records, prog_rows, crash = simulate_user(eng, user_rng, uid, args.weeks)
        row = {"user_id": uid, "level": ui["level"], "goal": ui["goal"], "location": ui["location"],
               "age": ui["age"], "days": ui["days"], "minutes": ui["duration"],
               "limited_dumbbell": ui["limited_dumbbell_weight"], "plans_checked": len(records),
               "weeks_done": len(prog_rows)}
        passed = {rule: True for rule in ALL_RULES}
        tested = {rule: 0 for rule in ALL_RULES}
        failed = {rule: 0 for rule in ALL_RULES}
        for stage, checks in records:
            for rule, (ok, msg) in checks.items():
                if rule not in ALL_RULES:
                    continue
                tested[rule] += 1
                if not ok:
                    failed[rule] += 1
                    passed[rule] = False
                    failure_rows.append({"user_id": uid, "stage": stage, "rule": rule, "detail": msg,
                                         "profile": json.dumps(ui, default=str)})
        passed["M5_no_crash"] = crash is None
        tested["M5_no_crash"] = 1
        if crash:
            failed["M5_no_crash"] = 1
            failure_rows.append({"user_id": uid, "stage": "crash", "rule": "M5_no_crash", "detail": crash,
                                 "profile": json.dumps(ui, default=str)})
        for rule in ALL_RULES:
            row[f"{rule}_tested"] = tested[rule]
            row[f"{rule}_failed"] = failed[rule]
        row["completed_simulation"] = len(prog_rows) == args.weeks
        row["all_passed"] = (row["completed_simulation"] and all(passed.values()) and
                             all(tested[r] > 0 for r in ALL_RULES))
        user_rows.append(row)
        for p in prog_rows:
            prog_all.append({"user_id": uid, "level": ui["level"], **p})
        if uid % 50 == 0:
            print(f"  {uid}/{args.n} users simulated")

    users = pd.DataFrame(user_rows)
    failures = pd.DataFrame(failure_rows, columns=["user_id", "stage", "rule", "detail", "profile"])
    summary = pd.DataFrame([{
        "rule": rule, "description": text,
        "checks": int(users[f"{rule}_tested"].sum()),
        "failed": int(users[f"{rule}_failed"].sum()),
        "pass_rate_%": (round(100 * (1 - users[f"{rule}_failed"].sum() / users[f"{rule}_tested"].sum()), 2)
                        if users[f"{rule}_tested"].sum() else float("nan")),
        "users_with_failure": int((users[f"{rule}_failed"] > 0).sum()),
    } for rule, text in ALL_RULES.items()])
    by_level = (users.groupby("level")["all_passed"].mean() * 100).round(2).rename("users_all_passed_%").to_frame()
    by_level.insert(0, "users", users.groupby("level").size())
    prog_df = pd.DataFrame(prog_all)
    prog_summary = (prog_df.groupby("week")[["reps_bump", "bodyweight_reps", "weight_stage", "difficulty_bump"]]
                    .mean().round(2)) if not prog_df.empty else pd.DataFrame()

    users.to_csv(out / "multiweek_users.csv", index=False)
    failures.to_csv(out / "multiweek_failures.csv", index=False)
    summary.to_csv(out / "multiweek_summary.csv", index=False)
    by_level.to_csv(out / "multiweek_by_level.csv")
    prog_summary.to_csv(out / "multiweek_progression.csv")

    print("\nMULTI-WEEK TEST RESULTS")
    print(summary[["rule", "checks", "failed", "pass_rate_%", "users_with_failure"]].to_string(index=False))
    print(f"\nUsers with every rule passed in every week: {int(users['all_passed'].sum())} / {len(users)}")
    print(f"Users completing all requested transitions: {int(users['completed_simulation'].sum())} / {len(users)}")
    print("\nBy level:\n", by_level.to_string())
    print("\nAverage progression state after each week:\n", prog_summary.to_string())
    print(f"\nFiles saved in {out.resolve()}")


if __name__ == "__main__":
    main()
