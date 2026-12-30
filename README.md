# FitRecommend — Personalized Workout Recommender

FitRecommend is a Final Year Project (FYP) that recommends personalized weekly workout plans based on a user's fitness goal, experience, age, workout location, available equipment and schedule. It adjusts future workouts using the user's feedback.

**Developer:** Richard Abbas Mohd Nor (DSC2309167)  
**Programme:** Bachelor of Engineering in Data Science, Xiamen University Malaysia  
**Project year:** 2026

**Quick links:** [Try the app](#1-try-the-application) · [Local setup](#4-set-up-the-application-on-your-computer) · [Supabase](#5-optional-connect-your-own-supabase-database) · [Deploy](#6-deploy-to-streamlit-community-cloud-optional) · [Testing](#7-run-the-evaluation-tests) · [Notebooks](#8-run-the-jupyter-notebooks-optional)

## 1. Try the application

- **Online application:** [Open FitRecommend on Streamlit](https://gym-app-rbzv2cwrmljwxfe4ccwybd.streamlit.app/) (published project link; availability depends on the deployment).
- **Demonstration:** See [Demo/demo video.docx](Demo/demo%20video.docx).
- **Run on your own computer:** follow Section 4 below.

You can try the local recommendation system without a Supabase account or API key. A database connection is needed for saved accounts, cross-session progress and stored survey responses.

## 2. How the system works

1. **User profile:** collect the user's fitness goal, age, experience, location, equipment and preferred workout schedule.
2. **Safety filtering:** exclude exercises that do not meet the applicable equipment, difficulty, location, age and feedback rules.
3. **Content-based ranking:** use cosine similarity to compare eligible exercise features with the user's ideal exercise, then apply ranking bonuses and feedback penalties.
4. **Weekly plan assembly:** choose exercises and arrange warm-ups, main workouts, finishers and cool-downs where suitable, within the estimated session time.
5. **Feedback and adaptation:** update the next week's plan using workout difficulty, exercise flags and logged performance. K-means exercise clusters help identify similar alternatives when exercises need replacing.
6. **Storage:** Streamlit provides the user interface; Supabase stores account state, feedback and research survey records when configured.

The app is a research prototype for adults aged 18 and above. Its safety rules are software constraints, not a clinical safety guarantee.

## 3. Repository structure

The following structure matches the main branch inspected on 30 December 2026. Secondary result files are grouped by purpose below rather than listed individually.

```text
gym-app/
├── .streamlit/                       # Streamlit configuration
├── .gitignore                        # Files excluded from Git
├── README.md                         # This guide
├── fitrecommend (1).py               # Main Streamlit app and recommendation engine
├── exercise_kb_final.csv             # Final exercise knowledge base
├── requirements.txt                  # Python packages for the application
├── Database/
│   ├── README.md
│   └── supabase_schema.sql           # Database structure reference
├── Dataset/
│   ├── free_exercise_db.csv           # Original exercise data
│   └── megaGymDataset.csv             # Original exercise ratings data
├── Demo/
│   └── demo video.docx
├── Testing/
│   ├── engine_loader.py
│   ├── safety_test.py
│   ├── multiweek_test.py
│   └── regression_test.py
├── notebook/
│   ├── data preprocessing.ipynb
│   ├── exercise_clustering.ipynb
│   ├── recommendation_relevance_analysis.ipynb
│   ├── usability_analysis.ipynb
│   └── evaluation_analysis.ipynb
└── Evaluation result/                # Saved CSV tables, figures and test logs
    ├── safety_*.csv
    ├── multiweek_*.csv
    ├── relevance_*.csv
    ├── sus_*.csv
    ├── regression_results.txt
    └── other summaries, plots and metadata
```

**Important:** Keep `exercise_kb_final.csv` in the same folder as `fitrecommend (1).py`. The application reads this file directly. Do not move it into the `Dataset/` folder.

## 4. Set up the application on your computer

### Step 1 — Install Python

Download Python from [python.org](https://www.python.org/downloads/). Python 3.12 is recommended for this guide.

On Windows, select the option to add Python to PATH during installation if it is offered. Open PowerShell and check:

```powershell
python --version
```

### Step 2 — Download the project

Choose **one** method.

**Option A — Download ZIP (easiest)**

1. Open [the GitHub repository](https://github.com/rchrdbas/gym-app).
2. Click the green **Code** button and select **Download ZIP**.
3. Extract the ZIP file.
4. Open the extracted `gym-app-main` folder in File Explorer.
5. Click the folder address bar, type `powershell` and press Enter.

**Option B — Use Git**

Install [Git](https://git-scm.com/downloads), open a terminal and run:

```bash
git clone https://github.com/rchrdbas/gym-app.git
cd gym-app
```

You should now be inside the folder that contains `requirements.txt` and `fitrecommend (1).py`.

### Step 3 — Create a virtual environment and install the packages

A virtual environment keeps this project's Python packages separate from your other projects.

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

**macOS / Linux:**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
```

The main packages are Streamlit, pandas, NumPy, scikit-learn, Supabase and Plotly. The current requirements file does not fully pin package versions; save a package list when reproducing a particular run.

### Step 4 — Start the Streamlit application

**Windows:**

```powershell
.\.venv\Scripts\python.exe -m streamlit run "fitrecommend (1).py"
```

**macOS / Linux:**

```bash
.venv/bin/python -m streamlit run "fitrecommend (1).py"
```

The app should open in your browser. If it does not, visit [http://localhost:8501](http://localhost:8501), or use the local URL printed in your terminal.

Leave the terminal open while using the app. Press **Ctrl + C** in the terminal to stop it.

### Step 5 — Use the application

1. Select **Create My Workout Plan**.
2. Enter your age, experience level, fitness goal, location, available equipment, number of workout days and session duration.
3. Select **Generate My Plan**.
4. The exercise suitability survey may appear. It is optional in this version; select **Continue to workout plan / Skip survey** to test the app without a database.
5. Open your current workout and expand an exercise card to see the instructions, pictures (when available), sets and repetitions.
6. Enter the repetitions actually completed in each set and the weight used, in kg or lbs, where applicable.
7. Select **Complete & Rate Workout** and submit your difficulty rating and any exercise-specific feedback.
8. Open **My Progress** to see your progression and logged weights. The system adapts the next plan according to your weekly feedback.

In guest mode, your progress is temporary. It may be lost when the browser session ends. You do not have to complete real workouts to review the application during a demo.

## 5. Optional: connect your own Supabase database

Skip this section if you only want to generate workouts or run the automated tests.

### Step 1 — Create a separate Supabase project

1. Open [Supabase](https://supabase.com/) and sign in.
2. Create a **new, empty project** for development or testing.
3. Open its SQL Editor.

Do not use the original research database or request the developer's private API keys.

### Step 2 — Set up the tables

Read [Database/README.md](Database/README.md) and [Database/supabase_schema.sql](Database/supabase_schema.sql). The SQL file records the five public tables and their constraints:

| Table | Purpose |
|---|---|
| `users` | Nickname and salted, hashed PIN |
| `user_state` | User profile, plan, progress and other saved state |
| `session_ratings` | Session difficulty, satisfaction rating and notes |
| `workout_feedback` | Individual workout feedback records |
| `recommendation_relevance` | The exercise suitability survey and its answers |

The supplied schema is a structure reference, not a complete deployment migration. For a **new empty test project only**, run a copy of the schema in SQL Editor, then add the following two fields required by the current app. They are not present in the supplied schema snapshot.

```sql
ALTER TABLE public.session_ratings
  ADD COLUMN IF NOT EXISTS saved_at timestamptz DEFAULT now();

ALTER TABLE public.recommendation_relevance
  ADD COLUMN IF NOT EXISTS submitted_at timestamptz;
```

Keep Row Level Security (RLS) enabled. This app uses custom nickname/PIN authentication in the Streamlit server, not Supabase Auth. For an isolated prototype, keep all five tables inaccessible to direct anonymous or signed-in client requests and grant only the necessary server role access. For example, on the fresh test project, after reviewing the schema:

```sql
REVOKE ALL ON TABLE
  public.users, public.user_state, public.session_ratings,
  public.workout_feedback, public.recommendation_relevance
FROM PUBLIC, anon, authenticated;

GRANT USAGE ON SCHEMA public TO service_role;
GRANT SELECT, INSERT, UPDATE ON TABLE
  public.users, public.user_state, public.session_ratings,
  public.workout_feedback, public.recommendation_relevance
TO service_role;
```

Make sure the Data API is enabled for the required schema, and verify the server role's permissions on the identity sequences if an insert fails. Do not disable RLS or add a policy that permits everyone to read the tables. These setup steps require testing in your own project; they do not change the original deployment.

### Step 3 — Add local secrets

Find the new project's **Project URL** and server-only **secret API key** (or compatible legacy service-role key) in Supabase's API Keys settings.

Create a file named `secrets.toml` inside the existing `.streamlit` folder. Replace the placeholder values below with your own project's details.

```toml
SUPABASE_URL = "https://YOUR-PROJECT-REF.supabase.co"
SUPABASE_KEY = "YOUR_SERVER_ONLY_SECRET_KEY"
```

The optional `SUPABASE_RESEARCH_KEY` setting can specify a separate server key for the research table. If omitted, the app uses `SUPABASE_KEY`.

**Never upload `.streamlit/secrets.toml` to GitHub.** A server secret key can bypass RLS and must remain on the server. Do not put it into a screenshot, a public document or browser-side code.

### Step 4 — Test the connection

Restart Streamlit. Select **Sign In / Create Account (Optional)** on the home page.

Use a test nickname and PIN, generate a plan, submit a test workout rating, then sign out and sign back in. Check that the saved plan and feedback can be recovered. Check the appropriate tables in Supabase Table Editor. Survey submissions require the `recommendation_relevance` table and a sufficient eligible exercise pool.

Do not enter real participant data into an unreviewed development database. A public production service needs stronger authentication, authorization, rate limits and privacy controls.

## 6. Deploy to Streamlit Community Cloud (optional)

1. Upload the application files to your own GitHub repository or fork this repository.
2. Sign in at [share.streamlit.io](https://share.streamlit.io/).
3. Select **Create app** and choose the GitHub repository.
4. Set the branch to `main`.
5. Set the main file path to **`fitrecommend (1).py`**.
6. If using your own Supabase project, paste your private TOML settings into **Advanced settings → Secrets**. Otherwise leave secrets unconfigured for guest use.
7. Select **Deploy**, wait for the packages to install, and open the generated app URL.

See [Streamlit deployment instructions](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) and [secrets management](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management).

## 7. Run the evaluation tests

These tests use generated profiles and mock Streamlit state. No database or human participant is needed.

Open a new terminal **in the repository root**. Run each command separately.

**Windows (PowerShell):**

```powershell
.\.venv\Scripts\python.exe Testing/safety_test.py --app "fitrecommend (1).py" --n 1000 --seed 42 --out results
.\.venv\Scripts\python.exe Testing/multiweek_test.py --app "fitrecommend (1).py" --n 1000 --weeks 4 --seed 42 --out results
.\.venv\Scripts\python.exe Testing/regression_test.py
```

For macOS/Linux, use `.venv/bin/python` instead of `.\.venv\Scripts\python.exe` in each command.

| Test | What it checks |
|---|---|
| Safety | Equipment, difficulty, location, age rule, joint-pain exclusions, number of days, estimated time and main block |
| Multi-week | 1,000 synthetic users over four requested feedback transitions; checks substitutions, stability, progression and reliability |
| Regression | Seven targeted checks for previously identified engine issues |

The first two tests save newly generated CSV files into `results/`. The regression test prints its success or failure messages in the terminal. To save its log on Windows:

```powershell
.\.venv\Scripts\python.exe Testing/regression_test.py 2>&1 | Tee-Object -FilePath results/regression_results.txt
```

Run the safety or multi-week command once before saving this log, so that the `results/` folder exists.

For a quick check, replace `--n 1000` with `--n 10`. Larger runs can take several minutes or longer. The seed makes the generated inputs repeatable; results can change with the code, dataset and package versions.

Previously saved outputs are available in [Evaluation result/](Evaluation%20result/). They represent the tested versions, not a guarantee that the latest app will give the same numbers.

## 8. Run the Jupyter notebooks (optional)

The final knowledge base is already included. Running these notebooks is not required to start Streamlit.

Install the extra notebook packages from the repository root:

```powershell
.\.venv\Scripts\python.exe -m pip install jupyterlab matplotlib seaborn rapidfuzz scipy openpyxl
.\.venv\Scripts\python.exe -m jupyter lab
```

On macOS/Linux, replace the Python path with `.venv/bin/python`.

Open the `notebook/` folder in JupyterLab and use the Python 3 kernel. Check the current working folder with `Path.cwd()` (import `Path` from `pathlib` first).

| Notebook | Instructions |
|---|---|
| `data preprocessing.ipynb` | Cleans and merges the two source datasets. Replace the original author's absolute Windows CSV paths with the local paths to `Dataset/free_exercise_db.csv` and `Dataset/megaGymDataset.csv` (for example, `../Dataset/...` if the working folder is `notebook/`). Run all cells. |
| `exercise_clustering.ipynb` | Run after preprocessing. It reads `exercise_kb_final.csv` from its working folder and adds cluster IDs for substitution. Keep both notebooks' working folders consistent. |
| `evaluation_analysis.ipynb` | Recalculates technical results from existing test CSVs. Copy the original `safety_*.csv` and `multiweek_*.csv` from the new `results/` folder (or the saved outputs) to a `results/` subfolder beside the notebook. |
| `recommendation_relevance_analysis.ipynb` | Calculates precision, estimated recall, F1, MAP and paired Wilcoxon comparison from item-level survey judgements. |
| `usability_analysis.ipynb` | Calculates SUS scores, supplementary questionnaire statistics and charts from individual questionnaire responses. |

Use **Run → Run All Cells**. After rebuilding the knowledge base, review the output and copy the final clustered CSV to the repository root if you want the app to use it. Back up the supplied CSV first.

For the last two notebooks, the item-level inputs are not included in the public repository. With approved, de-identified data, provide the following files inside a `data/` subfolder beside the notebooks:

- `relevance_imported_records.csv` with the expected study fields, including `user_id`, `protocol`, `profile`, `items` and `answers`.
- `usability_simulated_or_unverified.csv` with the expected questionnaire fields Q1–Q14 and optional Q15–Q17 comments; alternatively, update the input path to a compatible actual questionnaire export.

Keep the actual data source documented. The saved relevance records are imported records; the saved usability records are simulated or unverified. Their analyses demonstrate the calculation workflow and are not verified evidence from real human participants. Do not replace missing research inputs with invented participant responses. The published summary CSVs and figures can be inspected without rerunning these notebooks.

Notebook-generated evaluation outputs are written to `analysis_outputs/` in the working folder.

## 9. Troubleshooting

| Problem | What to do |
|---|---|
| `python` is not recognised | Install Python and reopen the terminal. On Windows, try `py --version`. |
| `ModuleNotFoundError` | Re-run the package installation using the same virtual environment. |
| Streamlit function is missing | Update Streamlit in your environment; the app uses modern widgets. |
| Exercise CSV not found | Confirm that the final CSV is beside the application file. |
| Cannot sign in or save feedback | Check the project URL, server key, table columns (including `saved_at`), Data API permissions and RLS configuration. |
| Survey fails to submit | Check the research table, server key, `submitted_at` column and eligible exercise count. |
| Notebook cannot find inputs | Check the working folder and update the required file paths. |
| Exercise pictures do not load | Check the internet connection. Some exercises do not have available photos. |

## 10. Data sources and privacy

- [Free Exercise DB](https://github.com/yuhonas/free-exercise-db) — exercise metadata, instructions and exercise images.
- [MegaGym exercise dataset](https://www.kaggle.com/datasets/niharika41298/gym-exercise-data/data) — exercise information and ratings.
- [Supabase API key guidance](https://supabase.com/docs/guides/getting-started/api-keys) — database access and server credentials.
- [Supabase Data API security](https://supabase.com/docs/guides/api/securing-your-api) — permissions and RLS guidance.

Respect the original datasets' licences and attribution requirements. Never commit API keys, PIN hashes, account records, private database exports, participant identities or identifiable survey responses. Keep local virtual environments (`.venv/`) and private notebook data out of Git as well.

This repository is submitted for academic review and demonstration of the FitRecommend system.
