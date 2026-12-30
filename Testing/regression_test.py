"""Deterministic regression checks for the revised recommendation engine.
Run: python regression_test.py
No participant data, Streamlit server or Supabase connection required.
"""
import copy
import unittest

from engine_loader import default_app, load_engine
from safety_test import check_plan


class EngineRegression(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.eng = load_engine(default_app())

    def setUp(self):
        eng = self.eng
        ss = eng.st.session_state
        ss.clear()
        for k, v in eng._defaults.items():
            ss[k] = copy.deepcopy(v)
        ss.profile = dict(eng.default_profile, age=25, level="Beginner",
                          goal="Muscle Gain", location="Home", equipment=["Dumbbells"],
                          days=3, duration=30, limited_dumbbell_weight=True, max_dumbbell_kg=10)
        self.ss = ss

    def test_budget_fit_preserves_rest_sets_and_tempo(self):
        eng = self.eng
        row = eng.exercise_kb[(eng.exercise_kb.exercise_category == "resistance") &
                              (eng.exercise_kb.movement_type == "unilateral")].iloc[0]
        rx = {"sets": 3, "target_reps": 12, "reps": "12 reps per side · 3-1-1-0 tempo",
              "rest": "90 seconds", "seconds": 3*12*2*6 + 2*90, "setup": 30}
        resized = eng.fit_prescription_to_budget(row, rx, rx["seconds"]+30-72, minimum_reps=8)
        self.assertEqual(resized["target_reps"], 10)
        self.assertEqual(resized["sets"], 3)
        self.assertEqual(resized["rest"], "90 seconds")
        self.assertIn("tempo", resized["reps"])
        self.assertIsNone(eng.fit_prescription_to_budget(row, rx, 100, minimum_reps=8))

    def test_over_level_swap_does_not_bypass_filter(self):
        eng = self.eng
        pool = eng.exercise_kb
        row = pool[(pool.exercise_category == "resistance") &
                   (pool.difficulty_level == "intermediate") &
                   (pool.equipment_needed == "dumbbells") &
                   pool.location_suitability.apply(lambda v: "home" in v)].iloc[0]
        self.ss.progression["exercise_swaps"]["old"] = row.exercise_name
        safe = eng.safety_filter(pool, eng._backend_profile())
        self.assertNotIn(row.exercise_name, set(safe.exercise_name))

    def test_heavy_and_pain_removed_and_time_limit_enforced(self):
        eng = self.eng
        self.ss.weekly_plan = eng.generate_plan()
        old = self.ss.weekly_plan
        self.assertFalse(old.empty)
        name = old[old.Section == "Main"].iloc[0].Exercise
        eng.record_tag(name, eng.TAG_TOO_HEAVY)
        pain = old[(old.Section == "Main") & (old.Exercise != name)].iloc[0].Exercise
        eng.blacklist_exercise(pain)
        new = eng.generate_plan(keep=old)
        self.assertNotIn(name, set(new.Exercise))
        self.assertNotIn(pain, set(new.Exercise))
        checks = check_plan(eng, eng._backend_profile(), new)
        self.assertTrue(all(passed for passed, _ in checks.values()), checks)

    def test_fixed_weight_feedback_is_applied_once_per_week(self):
        eng = self.eng
        row = eng.exercise_kb[(eng.exercise_kb.exercise_category == "resistance") &
                              (eng.exercise_kb.equipment_needed == "dumbbells") &
                              (eng.exercise_kb.difficulty_level == "beginner")].iloc[0]
        name = row.exercise_name
        eng.save_weight(name, 10)
        for _ in range(3):
            eng.update_fixed_dumbbell_exercise(self.ss.progression, name, 8, 14, "Too Easy", self.ss.profile)
        self.assertNotIn(name, self.ss.progression["exercise_states"])
        eng.commit_fixed_dumbbell_feedback(self.ss.progression, ["Too Easy"]*3, self.ss.profile)
        self.assertEqual(self.ss.progression["exercise_states"][name]["target_reps"], 10)
        eng.update_fixed_dumbbell_exercise(self.ss.progression, name, 10, 14, "Too Easy", self.ss.profile)
        eng.commit_fixed_dumbbell_feedback(self.ss.progression, ["Too Easy", "Too Hard"], self.ss.profile)
        self.assertLessEqual(self.ss.progression["exercise_states"][name]["target_reps"], 10)

    def test_score_is_not_similarity(self):
        eng = self.eng
        profile = eng._backend_profile()
        ranked = eng.rank_exercises(eng.safety_filter(eng.exercise_kb, profile), profile, {})
        self.assertTrue(ranked.cosine_similarity.between(0, 1.0000001).all())
        self.assertTrue((ranked.recommendation_score > ranked.cosine_similarity).any())

    def test_time_budget_retention(self):
        eng = self.eng
        # Reproduce a tightly packed 30-minute session; progress and rebuild.
        self.ss.weekly_plan = eng.generate_plan()
        old = self.ss.weekly_plan
        self.ss.progression["reps_bump"] = 4
        self.ss.progression["bodyweight_reps"] = 8
        fresh = eng.generate_plan(keep=old)
        self.assertFalse(fresh.empty)
        self.assertTrue((fresh.groupby("Day").Seconds.sum() <= 1800).all())
        for day, group in old[old.Section == "Main"].groupby("Day"):
            current = fresh[(fresh.Day == day) & (fresh.Section == "Main")]
            self.assertTrue(set(group.Exercise).issubset(set(current.Exercise)))

    def test_no_fit_is_reported_rather_than_bypassing_safety(self):
        eng = self.eng
        self.ss.blacklisted_exercises = {n.lower() for n in eng.exercise_kb.exercise_name}
        plan = eng.generate_plan()
        self.assertTrue(plan.empty)
        self.assertTrue(plan.attrs.get("planning_notes"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
