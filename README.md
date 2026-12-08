# Evaluation of FitRecommend (Layer A: automatic tests, no participants)

Tested app: `fitrecommend (1).py` and `exercise_kb_final.csv` (284 exercises), GitHub commit `01c13d0` (29 Nov 2026).
Random seed: 42 (same seed = same profiles and same results).

## Files
| File | Purpose |
| --- | --- |
| engine_loader.py | Loads the engine from the app file without starting Streamlit |
| safety_test.py | Test 1: first plan of 1,000 random profiles, 8 rules (R1-R8) |
| multiweek_test.py | Test 2: 1,000 simulated users x 4 weeks of feedback, R1-R8 plus M1-M5 |
| results/ | Output tables (CSV) |

## How to run (from this folder)
```
pip install pandas numpy scikit-learn
python safety_test.py
python multiweek_test.py            # about 20 minutes
```
The scripts find the app file in the parent folder. Use `--app "path"`, `--n`, `--weeks`, `--seed` to change this.
Run them again after any change to the engine or to the knowledge base.

## Do not push
Real participant data, the `data/` export from Supabase, and `.streamlit/secrets.toml`.
