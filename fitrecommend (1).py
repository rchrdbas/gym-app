# =============================================================================
# BIG PICTURE
# --------------------------------------
#   1. KNOWLEDGE BASE  - load a CSV of exercises -> clean table `exercise_kb`.
#   2. ENGINE          - safety_filter -> rank_exercises -> assemble_weekly_plan
#   3. USER INTERFACE  - Mobile-first, bright-theme Streamlit pages + router
#
# REMINDER: Streamlit re-runs this whole file on every click, so anything that
# must be remembered (current page, plan, feedback, progression...) lives in
# `st.session_state`.
# =============================================================================

import hashlib
import json
import re
import secrets
import time
from datetime import datetime, timezone
from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction import DictVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Optional interactive Plotly charts (falls back cleanly to Streamlit native charts)
try:
    import plotly.express as px
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False

# =============================================================================
# TUNABLE CONSTANTS - change these numbers to tweak the algorithm
# =============================================================================
SECONDS_PER_REP = 4                 # estimated time to perform one repetition
TEMPO_SECONDS_PER_REP = 6           # estimated time per rep under 3-1-1-0 slow eccentric tempo
SETUP_SECONDS_PER_EXERCISE = 30     # walking to the rack, loading weights, etc. (0 = pure formula)
WARMUP_SECONDS = 300                # 5-minute dynamic warm-up
COOLDOWN_SECONDS = 300              # 5-minute static cooldown
COUNT_WARMUP_COOLDOWN_IN_DURATION = True   # True: warm-up + cooldown come out of the chosen session length
MAX_RESISTANCE_EXERCISES = 8        # safety cap so very long sessions don't explode
MIN_UNILATERAL_PER_SESSION = 1      # at least this many one-limb exercises per session

# Progressive-overload settings (see evaluate_week below).
# Sets stay fixed. Favourable feedback may raise reps; when they reach the top of the rep
# target, the user adds weight and the reps start again ("double progression").
PERFECT_REP_STEP = 1                # a "Perfect" week adds 1 rep per set
EASY_REP_STEP = 2                   # a "Too Easy" week adds 2 reps per set
MAX_BODYWEIGHT_EXTRA_REPS = 10      # exercises without weights can grow this far above the start
MAX_DIFFICULTY_BUMP = 1             # allow at most ONE tier above the self-rated level

# Fixed / limited dumbbell weight progression settings (when user cannot add heavier dumbbells):
#   Tier 1: Capped rep-range climb (e.g., target 7 -> user did 10 -> next target 8–9, up to ceiling)
#   Tier 2: Time-Under-Tension tempo modifier (3-1-1-0) once rep ceiling is reached
#   Tier 3: Biomechanical / unilateral exercise swap once rep ceiling is mastered with tempo
FIXED_DB_COMPOUND_CEILING = 15      # rep ceiling for compound exercises at max dumbbell weight
FIXED_DB_ISOLATION_CEILING = 20     # rep ceiling for isolation exercises at max dumbbell weight
FIXED_DB_MAX_REP_JUMP = 2           # max +reps added in one week when user beats target
FIXED_DB_CEILING_CONFIRM = 2        # weeks hitting rep ceiling before advancing to Tempo or Exercise Swap
DUMBBELL_LIKE_EQUIPMENT = {"dumbbells", "kettlebells", "e-z curl bar", "medicine ball"}

# Equipment whose load the user chooses in kg (everything else progresses by reps only).
WEIGHTED_EQUIPMENT = {"dumbbells", "barbell", "e-z curl bar", "kettlebells", "machine", "cable", "medicine ball"}

# Feedback tag names
TAG_TOO_HEAVY = "Too Heavy"
TAG_EXHAUSTING = "Cardiovascularly Exhausting"
TAG_JOINT_PAIN = "Joint Pain"

# Age and beginner safety rules (design decisions, not taken from a guideline)
MIN_AGE = 18                        # the app is for adults
SENIOR_AGE = 50                     # from this age: no jump / plyometric exercises, slightly more rest
SENIOR_EXTRA_REST = 15              # seconds added to rest on strength exercises

LEVEL_RANK = {"beginner": 1, "intermediate": 2, "advanced": 3}
LEVEL_NAMES = {1: "beginner", 2: "intermediate", 3: "advanced"}
SAME_LEVEL_BONUS = 0.15            # ranking bonus for exercises at the user's own level
SECTION_ORDER = ["Warm-up", "Main", "Finisher", "Cooldown"]
WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

# --- Configuration & Initialization ---
st.set_page_config(
    page_title="FitRecommend",
    page_icon="💪",
    layout="centered",
    initial_sidebar_state="collapsed",
)


def full_rerun():
    """Rerun the entire app cleanly even when called from inside an @st.fragment."""
    try:
        st.rerun(scope="app")
    except TypeError:
        st.rerun()


def apply_bright_mobile_theme():
    """Injects a clean, bright daylight theme with enlarged mobile-friendly typography
    and generous touch targets for smartphone users."""
    custom_css = """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700;800&display=swap');
    html, body, .stApp, [class*="st-"], button, input, textarea, select {
        font-family: 'Poppins', -apple-system, 'Segoe UI', sans-serif !important;
    }
    /* keep icon fonts working */
    [data-testid="stIconMaterial"], .material-icons, .material-symbols-rounded {
        font-family: 'Material Symbols Rounded' !important;
    }
    /* 1. Bright, clean daylight background & high-contrast typography */
    :root {
        --primary-emerald: #059669;
        --primary-emerald-hover: #047857;
        --primary-emerald-soft: #ECFDF5;
        --surface-card: #FFFFFF;
        --text-main: #0F172A;
        --text-muted: #475569;
        --border-subtle: #CBD5E1;
    }

    html, body, .stApp {
        background: radial-gradient(circle at 50% 0%, #ECFDF5 0%, #F8FAFC 45%, #F1F5F9 100%) !important;
        color: var(--text-main) !important;
        font-size: 18px !important;
    }

    /* Enlarge standard paragraphs, markdown, labels, and captions for mobile readability */
    .stMarkdown p, .stMarkdown li, .stText, label, .stRadio label, .stCheckbox label {
        font-size: 1.05rem !important;
        line-height: 1.6 !important;
        color: var(--text-main) !important;
    }

    .stCaption, [data-testid="stCaptionContainer"] p {
        font-size: 0.95rem !important;
        line-height: 1.5 !important;
        color: var(--text-muted) !important;
    }

    h1 {
        font-size: 2.1rem !important;
        font-weight: 800 !important;
        color: #064E3B !important;
        letter-spacing: -0.02em !important;
    }

    h2 {
        font-size: 1.55rem !important;
        font-weight: 700 !important;
        color: #0F172A !important;
    }

    h3 {
        font-size: 1.25rem !important;
        font-weight: 700 !important;
        color: #1E293B !important;
    }

    /* 2. Elevated white cards with crisp borders */
    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: var(--surface-card) !important;
        border: 1px solid #D1FAE5 !important;
        border-radius: 16px !important;
        padding: 0.35rem !important;
        box-shadow: 0 4px 14px rgba(15, 23, 42, 0.05) !important;
        transition: transform 0.18s ease, border-color 0.18s ease, box-shadow 0.18s ease !important;
    }

    div[data-testid="stVerticalBlockBorderWrapper"]:hover {
        border-color: #10B981 !important;
        box-shadow: 0 8px 22px rgba(5, 150, 105, 0.10) !important;
    }

    /* 3. Large, thumb-friendly buttons (min 50px height for mobile tap comfort) */
    .stButton > button {
        min-height: 50px !important;
        font-size: 1.05rem !important;
        font-weight: 700 !important;
        border-radius: 12px !important;
        padding: 0.6rem 1.1rem !important;
        background-color: #FFFFFF !important;
        color: #065F46 !important;
        border: 1.5px solid #10B981 !important;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.05) !important;
        transition: all 0.2s ease-in-out !important;
    }

    .stButton > button:hover {
        transform: translateY(-2px) !important;
        background-color: #ECFDF5 !important;
        border-color: #059669 !important;
        color: #047857 !important;
        box-shadow: 0 6px 16px rgba(5, 150, 105, 0.16) !important;
    }

    .stButton > button:active {
        transform: scale(0.98) !important;
    }

    /* Primary CTA buttons stand out in rich emerald */
    .stButton > button[kind="primary"] {
        background: linear-gradient(135deg, #059669 0%, #10B981 100%) !important;
        color: #FFFFFF !important;
        border: none !important;
    }

    .stButton > button[kind="primary"]:hover {
        background: linear-gradient(135deg, #047857 0%, #059669 100%) !important;
        color: #FFFFFF !important;
    }

    /* 4. Larger inputs, pills, segmented controls, tabs, and metrics */
    input, textarea, select, [data-baseweb="select"] > div {
        font-size: 1.05rem !important;
        min-height: 46px !important;
        border-radius: 10px !important;
    }

    button[data-baseweb="tab"] {
        font-size: 1.02rem !important;
        font-weight: 600 !important;
        padding: 0.65rem 0.9rem !important;
        min-height: 46px !important;
    }

    [data-testid="stMetricValue"] {
        font-size: 1.65rem !important;
        font-weight: 800 !important;
        color: #065F46 !important;
    }

    [data-testid="stMetricLabel"] {
        font-size: 0.98rem !important;
        font-weight: 600 !important;
        color: #475569 !important;
    }

    /* Alert boxes (info, success, warning) readable on bright background */
    [data-testid="stAlert"] p {
        font-size: 1.02rem !important;
        line-height: 1.55 !important;
    }

    /* Mobile viewport adjustments */
    @media (max-width: 640px) {
        .block-container {
            padding-top: 4.5rem !important;
            padding-left: 0.85rem !important;
            padding-right: 0.85rem !important;
            padding-bottom: 2.5rem !important;
        }
        h1 { font-size: 1.85rem !important; }
        h2 { font-size: 1.38rem !important; }
        h3 { font-size: 1.18rem !important; }
    }
    /* Progress section headers: prominent, full-width touch targets. */
    [data-testid="stExpander"] summary {
        min-height: 52px;
        padding: 0.8rem 1rem;
    }
    [data-testid="stExpander"] summary p {
        font-weight: 700 !important;
        font-size: 1.1rem !important;
    }
    /* Compact rep inputs only; retain native weight controls elsewhere. */
    [class*="st-key-compact_reps_"] [data-testid="stNumberInput"] button {
        display: none !important;
    }
    [class*="st-key-compact_reps_"] [data-testid="stHorizontalBlock"] {
        flex-wrap: nowrap !important;
        gap: 0.35rem !important;
    }
    [class*="st-key-compact_reps_"] [data-testid="stColumn"] {
        flex: 1 1 0 !important;
        min-width: 0 !important;
        width: 0 !important;
    }
    [class*="st-key-compact_reps_"] input {
        text-align: center !important;
        padding-left: 0.25rem !important;
        padding-right: 0.25rem !important;
    }
    /* Workout exercise cards only: stronger separation and readable titles. */
    [data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"] [class*="st-key-exercise_card_"][class*="_open_"]),
    [data-testid="stVerticalBlockBorderWrapper"]:has(> [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"] [class*="st-key-exercise_card_"][class*="_open_"]),
    [class*="st-key-exercise_panel_"] {
        border: 2px solid #059669 !important;
        border-left: 5px solid #059669 !important;
        border-radius: 16px !important;
        background: #FFFFFF !important;
        padding: 0.85rem !important;
        margin-bottom: 0.75rem !important;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.09) !important;
    }
    [class*="st-key-exercise_card_"][class*="_open_"] button,
    [class*="st-key-exercise_card_"][class*="_open_"] button p {
        font-size: 1.25rem !important;
        font-weight: 800 !important;
        line-height: 1.35 !important;
        text-align: left !important;
        white-space: normal !important;
        overflow-wrap: anywhere !important;
    }
    [class*="st-key-exercise_card_"][class*="_open_"] button {
        justify-content: flex-start !important;
        background: #ECFDF5 !important;
        min-height: 60px !important;
    }
    </style>
    """
    st.markdown(custom_css, unsafe_allow_html=True)


# Apply bright mobile-friendly styling
apply_bright_mobile_theme()


def new_progression():
    """Starting state of the progressive overload engine."""
    return {
        "reps_bump": 0,          # reps added for weighted exercises (goes back to 0 when weight goes up)
        "bodyweight_reps": 0,    # reps added for exercises without weights (never resets)
        "weight_stage": 0,       # how many times the plan has told the user to add weight
        "weight_up_week": 0,     # week number in which a weight increase applies (0 = none)
        "difficulty_bump": 0,    # how many tiers above your level we may recommend
        "exercise_states": {},   # per-exercise fixed-dumbbell overrides: {name: {"target_reps", "tempo_active", "ceiling_hits", "tier", "note"}}
        "exercise_swaps": {},    # Tier-3 biomechanical swaps: {old_name: new_unilateral_or_harder_name}
        "pending_fixed_feedback": {},  # per-exercise observations, committed once at week end
        "history": [],           # human-readable log shown on the Progress page
    }


# Default values for everything we want to remember between re-runs.
_defaults = {
    "page": "home",
    "feedback": {},                 # format: {exercise_name: {tag: count}}
    "weekly_plan": pd.DataFrame(),
    "selected_exercise": None,
    "completed_workouts": 0,
    "progression": new_progression(),   # overload state
    "weights": {},                      # {exercise_name: kg} counted weights (days with feedback submitted)
    "weight_drafts": {},                # {day: {exercise_name: kg}} typed but NOT counted until that day's feedback is submitted
    "weight_log": [],                   # [{"week", "exercise", "kg"}] one entry per exercise per week
    "actual_reps": {},                  # {exercise_name: int_reps} counted completed reps (days with feedback submitted)
    "rep_drafts": {},                   # {day: {exercise_name: list_of_set_reps}} typed but NOT counted until feedback is submitted
    "week_number": 1,
    "skipped_days": [],
    "skip_log": [],
    "weight_units": {},
    "week_feedback": {},                # {day: "Too Easy"/"Perfect"/"Moderate"/"Too Hard"} for this week
    "session_log": [],                  # one entry per rated session
    "blacklisted_exercises": set(),     # names removed forever after "Joint Pain"
    "blacklisted_patterns": set(),      # (joint_action, muscle_group) pairs removed forever
    "feedback_day": None,               # which day the feedback form is about
    "user_id": None,                    # logged-in user (None = guest)
    "nickname": None,
    "flash": None,                      # one-time message shown after a rerun
}

for _key, _value in _defaults.items():
    if _key not in st.session_state:
        st.session_state[_key] = _value

default_profile = {
    "age": 21, "level": "Beginner", "goal": "Muscle Gain", "location": "Gym",
    "equipment": None, "days": 4, "duration": 60,     # None = not chosen yet (Gym -> everything ticked)
    "limited_dumbbell_weight": False,                 # True when user has fixed/limited dumbbell weights
    "max_dumbbell_kg": 10.0,                          # heaviest available dumbbell in kg
}
if 'profile' not in st.session_state:
    st.session_state.profile = dict(default_profile)
else:
    for _pk, _pv in default_profile.items():
        st.session_state.profile.setdefault(_pk, _pv)


def navigate_to(page_name):
    """Switch page by changing the remembered page name (call full_rerun() after)."""
    st.session_state.page = page_name


def ordered_workout_days(plan):
    """Scheduled workout days in weekday order, not calendar dates."""
    if plan.empty or "Day" not in plan.columns:
        return []
    available = set(plan["Day"])
    return [day for day in WEEKDAYS if day in available]


def next_workout_day(plan, feedback):
    """Return the first scheduled session that has not been completed."""
    return next((day for day in ordered_workout_days(plan) if day not in feedback and day not in st.session_state.get("skipped_days", [])), None)


def friendly_adaptation_entry(entry):
    """Make older saved rep progression messages easy to read without changing saved data."""
    pattern = r"(Perfect|Too Easy)\s*(?:->|→)\s*\+(\d+)\s+reps? per set, same weight\."
    def rewrite(match):
        label, n = match.group(1), int(match.group(2))
        return (f"{label}. Next week, do {n} more rep{'s' if n != 1 else ''} per set where possible. "
                "Keep the same weight.")
    return re.sub(pattern, rewrite, str(entry))


def show_flash():
    """Show a one-time message (e.g. 'Feedback saved') then forget it."""
    flash = st.session_state.get("flash")
    if flash:
        kind, text = flash
        {"success": st.success, "warning": st.warning}.get(kind, st.info)(text)
        st.session_state.flash = None


# =============================================================================
# 1. DATA & KNOWLEDGE BASE BUILDER
# =============================================================================

KB_FILE = "exercise_kb_final.csv"   # produced by the preprocessing notebook (dp_final.ipynb)


@st.cache_data
def load_and_build_kb():
    """Load the knowledge base prepared OFFLINE in dp_final.ipynb.
    All preprocessing (Free Exercise DB cleaning, megaGym rating filter, hand-written
    warm-ups / cool-downs, compound / unilateral / joint-action labels) happens there.
    This function only reads the result and restores the column types."""
    path = Path(__file__).with_name(KB_FILE)
    try:
        kb = pd.read_csv(path, keep_default_na=False)
    except FileNotFoundError:
        st.error(f"{KB_FILE} was not found next to the app. Run dp_final.ipynb and upload the file.")
        st.stop()

    kb["location_suitability"] = kb["location_suitability"].apply(json.loads)
    kb["is_compound"] = kb["is_compound"].astype(str).str.lower().eq("true")
    for col in ["exercise_category", "major_muscle_group", "equipment_needed", "difficulty_level",
                "movement_type", "joint_action"]:
        kb[col] = kb[col].astype(str).str.strip().str.lower()
    kb["instructions"] = kb["instructions"].astype(str)
    for col in ["image_1", "image_2"]:
        if col not in kb.columns:
            kb[col] = ""
    kb["cluster_id"] = pd.to_numeric(kb["cluster_id"], errors="coerce").fillna(-1).astype(int) if "cluster_id" in kb.columns else -1
    return kb.drop_duplicates("exercise_name").reset_index(drop=True)


exercise_kb = load_and_build_kb()


EQUIPMENT_ORDER = ["dumbbells", "barbell", "e-z curl bar", "kettlebells", "bench", "pull-up bar", "dip bars", "resistance band",
                   "machine", "cable", "exercise ball", "foam roll", "lacrosse ball", "jump rope"]


def equipment_choices(kb):
    """Equipment labels for the profile form, built from exercise_kb_final.csv (bodyweight is always allowed)."""
    values = {str(v).strip().lower() for v in kb["equipment_needed"]} - {"bodyweight", ""}
    ordered = [v for v in EQUIPMENT_ORDER if v in values] + sorted(values - set(EQUIPMENT_ORDER))
    return [v.title() for v in ordered]


# =============================================================================
# 2. RECOMMENDATION ENGINE PIPELINE
# =============================================================================

def blacklist_mask(frame, names, patterns):
    """True for every row that is blacklisted, either because its NAME is
    banned or because it matches a banned (joint_action, muscle_group) PATTERN."""
    if frame.empty:
        return pd.Series(False, index=frame.index, dtype=bool)
    by_name = frame["exercise_name"].astype(str).str.lower().isin(names)
    by_pattern = pd.Series(
        [(a, g) in patterns for a, g in zip(frame["joint_action"], frame["major_muscle_group"])],
        index=frame.index, dtype=bool,
    )
    return by_name | by_pattern


def effective_level_rank(profile):
    """self-rated level (1-3) PLUS any 'harder variant' unlocked by progression."""
    base = LEVEL_RANK.get(str(profile["self_rated_fitness_level"]).lower(), 1)
    bump = (profile.get("progression") or {}).get("difficulty_bump", 0)
    return min(3, base + bump)


def safety_filter(exercises, profile):
    """STEP A: remove exercises that are unsafe or impossible for this user."""
    user_level = effective_level_rank(profile)
    allowed_equipment = {str(x).strip().lower() for x in profile["available_equipment"]}
    location = profile["workout_location"].strip().lower()
    banned_names = {str(x).lower() for x in profile.get("blacklisted_exercises", [])}
    banned_patterns = set(profile.get("blacklisted_patterns", []))
    rows = exercises.copy()
    level_nums = rows["difficulty_level"].map(LEVEL_RANK).fillna(3)
    # Progression swaps must satisfy the same hard difficulty rule as all other exercises.
    rows = rows[level_nums <= user_level]
    rows = rows[rows["equipment_needed"].astype(str).str.lower().isin(allowed_equipment) | (rows["equipment_needed"] == "bodyweight")]
    rows = rows[rows["location_suitability"].apply(lambda places: location in [str(p).lower() for p in places])]
    if int(profile.get("age") or 0) >= SENIOR_AGE:
        rows = rows[rows["exercise_category"] != "plyometrics"]
        rows = rows[~rows["exercise_name"].astype(str).str.lower().str.contains("jump|plyometric", regex=True)]
    rows = rows[~blacklist_mask(rows, banned_names, banned_patterns)]
    return rows.reset_index(drop=True)


def training_days(profile, n_days):
    """Weekly split (what each training day focuses on) based on fitness level."""
    level = str(profile.get("self_rated_fitness_level", "beginner")).lower()
    if level == "beginner":
        base = [
            {"label": "Full Body", "groups": ["quads", "chest", "back", "shoulders", "glutes", "core"], "finisher": None},
            {"label": "Full Body + Cardio", "groups": ["glutes", "back", "chest", "quads", "core", "shoulders"], "finisher": "cardio"},
            {"label": "Full Body + Flexibility", "groups": ["chest", "quads", "back", "glutes", "shoulders", "core"], "finisher": "flexibility"},
        ]
    elif level == "intermediate":
        base = [
            {"label": "Upper Body", "groups": ["chest", "back", "shoulders", "biceps", "triceps"], "finisher": None},
            {"label": "Lower Body", "groups": ["quads", "hamstrings", "glutes", "calves", "core"], "finisher": None},
            {"label": "Upper Body + Cardio", "groups": ["back", "chest", "shoulders", "biceps", "triceps"], "finisher": "cardio"},
            {"label": "Lower Body + Flexibility", "groups": ["hamstrings", "quads", "glutes", "calves", "core"], "finisher": "flexibility"},
        ]
    else:
        base = [
            {"label": "Upper Body (Strength)", "groups": ["chest", "back", "shoulders", "biceps", "triceps"], "finisher": None},
            {"label": "Lower Body (Strength)", "groups": ["quads", "hamstrings", "glutes", "calves", "core"], "finisher": None},
            {"label": "Push", "groups": ["chest", "shoulders", "triceps"], "finisher": None},
            {"label": "Pull + Cardio", "groups": ["back", "biceps", "shoulders"], "finisher": "cardio"},
            {"label": "Legs + Flexibility", "groups": ["quads", "hamstrings", "glutes", "calves", "core"], "finisher": "flexibility"},
        ]
    days_out = [dict(base[index % len(base)]) for index in range(n_days)]
    if str(profile.get("fitness_goal", "")).lower().replace(" ", "_") == "weight_loss":
        for d in days_out:
            d["finisher"] = "cardio"
            d["label"] = d["label"].split(" + ")[0] + " + Cardio"
    return days_out


def preferred_type(goal):
    """Compound lifts are preferred for every goal except Muscle Gain, where isolation
    work is equally useful for growing individual muscles (no preference)."""
    return None if str(goal).lower().replace(" ", "_") == "muscle_gain" else "compound"


def rating_score(value):
    """megaGym rating (8.0-10.0 after the notebook filter) scaled to 0.33-1.0; unrated = 0.5."""
    try:
        return round(min(max((float(value) - 7.0) / 3.0, 0.0), 1.0), 3)
    except (TypeError, ValueError):
        return 0.5


def exercise_features(row, profile):
    """What each exercise offers."""
    owned = {str(x).strip().lower() for x in profile["available_equipment"]}
    equipment = str(row["equipment_needed"]).lower()
    features = {
        "difficulty": str(row["difficulty_level"]).lower(),
        "own_equipment": 1.0 if equipment != "bodyweight" and equipment in owned else 0.0,
        "rating": rating_score(row.get("rating")),
    }
    if str(row["exercise_category"]).lower() == "resistance":
        features["type"] = "compound" if bool(row["is_compound"]) else "isolation"
    return features


def user_features(profile):
    """The user's 'ideal exercise': at their level, using the equipment they own, highly
    rated, and of the type that suits their goal."""
    ideal = {
        "difficulty": LEVEL_NAMES[effective_level_rank(profile)],
        "own_equipment": 1.0,
        "rating": 1.0,
    }
    if preferred_type(profile["fitness_goal"]):
        ideal["type"] = preferred_type(profile["fitness_goal"])
    return ideal


def feedback_penalty(tags):
    """Score reduction for one exercise from its negative feedback tags."""
    heavy = min(tags.get(TAG_TOO_HEAVY, 0), 3)
    exhausted = min(tags.get(TAG_EXHAUSTING, 0), 3)
    return 0.3 * heavy + 0.15 * exhausted


def rank_exercises(safe_pool, profile, feedback):
    """STEP B: score every safe exercise (cosine similarity to the user's ideal)."""
    if safe_pool.empty:
        return safe_pool.assign(recommendation_score=pd.Series(dtype=float))

    item_dicts = [exercise_features(row, profile) for _, row in safe_pool.iterrows()]
    vectorizer = DictVectorizer(sparse=True)
    matrix = vectorizer.fit_transform(item_dicts + [user_features(profile)])
    scores = cosine_similarity(matrix[-1], matrix[:-1]).ravel()

    ranked = safe_pool.copy()
    ranked["cosine_similarity"] = scores
    ranked["recommendation_score"] = scores

    own_level = LEVEL_NAMES[effective_level_rank(profile)]
    ranked.loc[ranked["difficulty_level"].astype(str).str.lower() == own_level, "recommendation_score"] += SAME_LEVEL_BONUS

    ranked["recommendation_score"] -= ranked["exercise_name"].map(
        lambda name: feedback_penalty(feedback.get(name, {})))
    return ranked.sort_values("recommendation_score", ascending=False, kind="stable").reset_index(drop=True)


# ---------------------------------------------------------------------------
# Prescription (sets / reps / rest) and the time-cost formula
# ---------------------------------------------------------------------------
def estimate_exercise_seconds(sets, reps, rest_seconds, sides=1, sec_per_rep=SECONDS_PER_REP):
    """(Sets x Reps x sec_per_rep) + ((Sets - 1) x Rest)."""
    work = sets * reps * sec_per_rep * sides
    rest = max(sets - 1, 0) * rest_seconds
    return work + rest


EXPERIENCE_LABELS = {
    "Beginner": "Beginner (0–6 months)",
    "Intermediate": "Intermediate (6–24 months)",
    "Advanced": "Advanced (2+ years)",
}


def rec_group(goal):
    g = str(goal).lower().replace(" ", "_")
    return {"weight_loss": "weight_loss", "general_fitness": "general_fitness"}.get(g, "hypertrophy")


DAYS_REC = {
    ("beginner", "hypertrophy"): (3, 3), ("intermediate", "hypertrophy"): (4, 4), ("advanced", "hypertrophy"): (4, 5),
    ("beginner", "weight_loss"): (3, 3), ("intermediate", "weight_loss"): (3, 4), ("advanced", "weight_loss"): (4, 4),
    ("beginner", "general_fitness"): (3, 3), ("intermediate", "general_fitness"): (3, 4), ("advanced", "general_fitness"): (4, 4),
}
DURATION_REC = {
    ("beginner", "hypertrophy"): (30, 45), ("intermediate", "hypertrophy"): (45, 60), ("advanced", "hypertrophy"): (60, 75),
    ("beginner", "weight_loss"): (30, 45), ("intermediate", "weight_loss"): (45, 60), ("advanced", "weight_loss"): (60, 75),
    ("beginner", "general_fitness"): (30, 45), ("intermediate", "general_fitness"): (40, 60), ("advanced", "general_fitness"): (45, 75),
}
WL_RESISTANCE_MIN = {"beginner": (30, 35), "intermediate": (35, 45), "advanced": (40, 50)}
WL_CARDIO_MIN = {"beginner": (15, 20), "intermediate": (20, 30), "advanced": (25, 30)}
WL_CARDIO_MAX_SHARE = 0.4


def _fmt_range(lo, hi, unit):
    return f"{lo} {unit}" if lo == hi else f"{lo}–{hi} {unit}"


def days_recommendation(level, goal):
    lo, hi = DAYS_REC[(str(level).lower(), rec_group(goal))]
    return lo, hi


def duration_recommendation(level, goal):
    return DURATION_REC[(str(level).lower(), rec_group(goal))]


def cardio_minutes(session_minutes, user_goal="general_fitness", level_rank=2):
    if user_goal == "weight_loss":
        level = LEVEL_NAMES.get(level_rank, "intermediate")
        target = WL_CARDIO_MIN[level][1]
        cap = int(session_minutes * WL_CARDIO_MAX_SHARE // 5 * 5)
        return int(max(5, min(target, cap)))
    return int(np.clip(round(session_minutes * 0.2 / 5) * 5, 5, 20))


GOAL_RANGES = {
    "strength":        {"reps": (1, 6),  "sets": (2, 4), "rest": (180, 300)},
    "muscle_gain":     {"reps": (5, 30), "sets": (2, 4), "rest": (60, 180)},
    "general_fitness": {"reps": (8, 15), "sets": (2, 3), "rest": (60, 120)},
    "weight_loss":     {"reps": (8, 15), "sets": (2, 4), "rest": (60, 120)},
}

BEGINNER_START = {
    "strength":        (3, 4, 6, 180),
    "muscle_gain":     (3, 8, 12, 90),
    "general_fitness": (2, 10, 12, 60),
    "weight_loss":     (3, 10, 12, 60),
}
EXPERIENCED_START = {
    "strength":        (4, 3, 5, 240),
    "muscle_gain":     (4, 6, 12, 120),
    "general_fitness": (3, 8, 12, 90),
    "weight_loss":     (4, 10, 15, 60),
}


def goal_key(user_goal):
    return user_goal if user_goal in GOAL_RANGES else "general_fitness"


def base_prescription(user_goal, level_rank=2):
    key = goal_key(user_goal)
    return (BEGINNER_START if level_rank <= 1 else EXPERIENCED_START)[key]


def is_weighted(equipment):
    return str(equipment).strip().lower() in WEIGHTED_EQUIPMENT


def is_dumbbell_equipment(equipment):
    return str(equipment).strip().lower() in DUMBBELL_LIKE_EQUIPMENT


def rep_limits(user_goal, level_rank=2):
    _, low, high, _ = base_prescription(user_goal, level_rank)
    goal_top = GOAL_RANGES[goal_key(user_goal)]["reps"][1]
    return low, high, min(goal_top, low + MAX_BODYWEIGHT_EXTRA_REPS)


def fixed_db_rep_ceiling(is_compound):
    """Upper rep target before triggering 3-1-1-0 tempo or unilateral exercise swap."""
    return FIXED_DB_COMPOUND_CEILING if bool(is_compound) else FIXED_DB_ISOLATION_CEILING


def prescribe_exercise(row, user_goal, session_minutes, progression, feedback, section, level_rank=2, age=0):
    category = str(row["exercise_category"]).lower()
    tags = feedback.get(row["exercise_name"], {})
    exhausted = min(tags.get(TAG_EXHAUSTING, 0), 2)

    if category == "cardio":
        minutes = max(5, cardio_minutes(session_minutes, user_goal, level_rank) - 5 * exhausted)
        return {"sets": 1, "reps": f"{minutes} minutes", "rest": "No rest",
                "seconds": minutes * 60, "setup": 0, "target_reps": None}

    if category in ("mobility", "flexibility"):
        sets, hold = 2, 30
        rest = 10 if section in ("Warm-up", "Cooldown") else 30
        label = "30 seconds" if category == "mobility" else "30 seconds per stretch"
        return {"sets": sets, "reps": label, "rest": f"{rest} seconds",
                "seconds": sets * hold + (sets - 1) * rest, "setup": 0, "target_reps": None}

    sides = 2 if (category == "resistance" and str(row["movement_type"]) == "unilateral") else 1
    suffix = " per side" if sides == 2 else ""

    tempo_active = False
    if category == "plyometrics":
        sets, reps, rest = 3, 10, 60
    else:
        sets, _, _, rest = base_prescription(user_goal, level_rank)
        low, top_weighted, top_bodyweight = rep_limits(user_goal, level_rank)
        if is_weighted(row["equipment_needed"]):
            reps = min(low + progression["reps_bump"], top_weighted)
        else:
            reps = min(low + progression["bodyweight_reps"], top_bodyweight)

        # Apply per-exercise Fixed-Dumbbell Progression override if present
        ex_state = (progression.get("exercise_states") or {}).get(row["exercise_name"])
        if ex_state is not None:
            reps = max(low, min(int(ex_state.get("target_reps", reps)),
                                fixed_db_rep_ceiling(row["is_compound"])))
            tempo_active = bool(ex_state.get("tempo_active", False))

    rest += 15 * exhausted
    if age >= SENIOR_AGE:
        rest += SENIOR_EXTRA_REST

    sec_per_rep = TEMPO_SECONDS_PER_REP if tempo_active else SECONDS_PER_REP
    seconds = estimate_exercise_seconds(sets, reps, rest, sides, sec_per_rep=sec_per_rep)
    tempo_tag = " · 3-1-1-0 tempo" if tempo_active else ""
    return {"sets": sets, "reps": f"{reps} reps{suffix}{tempo_tag}", "rest": f"{rest} seconds",
            "seconds": seconds, "setup": SETUP_SECONDS_PER_EXERCISE, "target_reps": reps}


def build_plan_row(row, rx, day, focus, section):
    category = str(row["exercise_category"]).lower()
    is_strength = category == "resistance"
    return {
        "Day": day, "Focus": focus, "Section": section,
        "Exercise": row["exercise_name"], "Sets": str(rx["sets"]), "Reps": rx["reps"], "Rest": rx["rest"],
        "Target": row["target_muscle"].title(),
        "Type": ("Compound" if bool(row["is_compound"]) else "Isolation") if is_strength else category.title(),
        "Movement": str(row["movement_type"]).title() if is_strength else "—",
        "Difficulty": row["difficulty_level"].title(),
        "Equipment": row["equipment_needed"].title(),
        "Instructions": row["instructions"],
        "Seconds": rx["seconds"] + rx["setup"],
        "Score": round(float(row.get("recommendation_score", 0) or 0), 3),
        "Similarity": round(float(row.get("cosine_similarity", 0) or 0), 4),
    }


def pick_support_exercises(pool, groups, target_seconds, section, exclude_names, rx_for):
    if pool.empty:
        return []
    ordered, seen = [], set(exclude_names)

    def queue(frame):
        for _, candidate in frame.iterrows():
            if candidate["exercise_name"] not in seen:
                seen.add(candidate["exercise_name"])
                ordered.append(candidate)

    for group in groups:
        queue(pool[pool["major_muscle_group"] == group].head(1))
    queue(pool[pool["major_muscle_group"].isin(groups)])
    queue(pool[pool["major_muscle_group"] == "other"])
    queue(pool)

    picked, total, idx = [], 0, 0
    while idx < len(ordered):
        rx = rx_for(ordered[idx], section)
        cost = rx["seconds"] + rx["setup"]
        if total + cost <= target_seconds:
            picked.append((ordered[idx], rx))
            total += cost
        idx += 1
    return picked


def fit_prescription_to_budget(row, rx, available_seconds, minimum_reps):
    """Return a copy of the desired prescription that fits, or None.
    Never shortens rest, removes sets, changes tempo, or crosses the starting rep floor.
    Applied only to resistance exercises when retaining/replacing prior main exercises.
    """
    cost = rx["seconds"] + rx["setup"]
    if cost <= available_seconds:
        return rx
    reps = rx.get("target_reps")
    if row["exercise_category"] != "resistance" or reps is None:
        return None
    sides = 2 if row["movement_type"] == "unilateral" else 1
    sec_per_rep = TEMPO_SECONDS_PER_REP if "tempo" in rx["reps"] else SECONDS_PER_REP
    saving = rx["sets"] * sides * sec_per_rep
    reduction = int(np.ceil((cost - available_seconds) / saving))
    fitted = reps - reduction
    if fitted < minimum_reps:
        return None
    adjusted = dict(rx)
    adjusted["target_reps"] = fitted
    adjusted["reps"] = re.sub(r"^\d+", str(fitted), rx["reps"], count=1)
    adjusted["seconds"] = rx["seconds"] - reduction * saving
    return adjusted


def assemble_weekly_plan(ranked, profile, feedback, keep=None):
    """STEP C: build the weekly schedule."""
    n_days = int(np.clip(profile["preferred_days_per_week"], 2, 6))
    session_minutes = int(np.clip(profile.get("session_duration_minutes", 60), 30, 90))
    day_indices = {
        2: [0, 3], 3: [0, 2, 4], 4: [0, 1, 3, 5],
        5: [0, 1, 3, 4, 6], 6: [0, 1, 2, 4, 5, 6]
    }[n_days]

    # Exclude reported overload from every section and every fallback.
    too_heavy = {name.casefold() for name, tags in feedback.items()
                 if tags.get(TAG_TOO_HEAVY, 0) > 0}
    if not ranked.empty:
        ranked = ranked[~ranked["exercise_name"].str.casefold().isin(too_heavy)]
    if ranked.empty:
        plan = pd.DataFrame()
        plan.attrs["planning_notes"] = ["No eligible exercises remain for your current profile and feedback."]
        return plan

    progression = profile.get("progression") or new_progression()
    if not profile.get("limited_dumbbell_weight", False):
        progression = {**progression, "exercise_states": {}, "exercise_swaps": {}}
    swaps = progression.get("exercise_swaps") or {}
    user_goal = str(profile.get("fitness_goal", "General Fitness")).lower().replace(" ", "_")
    split_days = training_days(profile, n_days)
    level_rank = LEVEL_RANK.get(str(profile.get("self_rated_fitness_level", "beginner")).lower(), 1)
    age = int(profile.get("age") or 0)
    minimum_reps, _, _ = rep_limits(user_goal, level_rank)

    total_budget = session_minutes * 60
    if COUNT_WARMUP_COOLDOWN_IN_DURATION:
        total_budget -= WARMUP_SECONDS + COOLDOWN_SECONDS

    prescriptions = {}

    def rx_for(row, section):
        # A prescription depends on the current profile and section, not the day.
        key = (row["exercise_name"], section)
        if key not in prescriptions:
            prescriptions[key] = prescribe_exercise(
                row, user_goal, session_minutes, progression, feedback, section, level_rank, age)
        return prescriptions[key]

    def duration(row, section):
        rx = rx_for(row, section)
        return rx["seconds"] + rx["setup"]

    planning_notes = []
    previous_by_name = (
        exercise_kb.drop_duplicates("exercise_name").set_index("exercise_name", drop=False)
        if keep is not None and not keep.empty else None
    )

    used, previous_muscles, muscle_usage, rows_out = set(), set(), {}, []

    for i, day_index in enumerate(day_indices):
        day = WEEKDAYS[day_index]
        session = split_days[i]
        finisher = session["finisher"]

        unused_candidates = ranked[~ranked["exercise_name"].isin(used)].copy()
        recycled_candidates = ranked[ranked["exercise_name"].isin(used)].copy()
        unused_candidates["previously_used"] = 0
        recycled_candidates["previously_used"] = 1
        candidates = pd.concat([unused_candidates, recycled_candidates], ignore_index=True)
        candidates["is_compound_int"] = candidates["is_compound"].astype(int)
        candidates["penalised"] = candidates["exercise_name"].map(
            lambda n: int(feedback_penalty(feedback.get(n, {})) > 0))
        candidates["muscle_usage"] = candidates["target_muscle"].astype(str).str.lower().map(
            lambda muscle: muscle_usage.get(muscle, 0))
        candidates = candidates.sort_values(
            ["previously_used", "is_compound_int", "penalised", "muscle_usage", "recommendation_score"],
            ascending=[True, False, True, True, False])

        resistance_pool = candidates[candidates["exercise_category"] == "resistance"]
        today_pool = resistance_pool[resistance_pool["major_muscle_group"].isin(session["groups"])]
        today_rows = [row for _, row in today_pool.iterrows()]
        finisher_pool = candidates[candidates["exercise_category"] == finisher]
        if finisher == "cardio":
            if user_goal == "weight_loss":
                finisher_pool = pd.concat([
                    finisher_pool, candidates[candidates["exercise_category"] == "plyometrics"]
                ])
            else:
                finisher_pool = candidates[candidates["exercise_category"].isin(["cardio", "plyometrics"])]

        main_budget = total_budget
        chosen, session_muscles, state = [], set(), {"time": 0}
        main_cap = MAX_RESISTANCE_EXERCISES

        def try_add(row, enforce_variety=True, allow_rep_fit=False, reserve=0):
            name = row["exercise_name"]
            if len(chosen) >= main_cap:
                return False
            if any(item["row"]["exercise_name"] == name for item in chosen):
                return False
            category = str(row["exercise_category"]).lower()
            muscle = str(row["target_muscle"]).lower()
            if enforce_variety and category == "resistance" and (muscle in previous_muscles or muscle in session_muscles):
                return False
            # Only resistance exercises qualify for the main block.
            if category != "resistance":
                return False
            rx = rx_for(row, "Main")
            if allow_rep_fit:
                desired = rx
                rx = fit_prescription_to_budget(row, rx, main_budget - state["time"] - reserve,
                                                minimum_reps)
                if rx is None:
                    return False
                if rx["target_reps"] != desired["target_reps"]:
                    planning_notes.append(
                        f"{day}: {name} target held at {rx['target_reps']} reps "
                        f"(planned {desired['target_reps']}) to fit your time limit.")
            cost = rx["seconds"] + rx["setup"]
            if state["time"] + cost + reserve > main_budget:
                return False
            chosen.append({"row": row, "rx": rx})
            state["time"] += cost
            if category == "resistance":
                session_muscles.add(muscle)
            return True

        def unilateral_count():
            return sum(1 for item in chosen if item["row"]["movement_type"] == "unilateral")

        prior_names = []
        if previous_by_name is not None:
            prior_names = list(keep.loc[(keep["Day"] == day) & (keep["Section"] == "Main"), "Exercise"])
        if prior_names:
            main_cap = min(main_cap, len(dict.fromkeys(prior_names)))

        eligible = candidates.drop_duplicates("exercise_name").set_index("exercise_name", drop=False)
        retained = [eligible.loc[name] for name in dict.fromkeys(prior_names)
                    if name in eligible.index and name not in swaps and
                    eligible.loc[name]["exercise_category"] == "resistance"]
        # When progressed reps would overflow the session, reserve the minimum
        # feasible cost for each retained exercise before allocating extra reps.
        def minimum_cost(row):
            rx = rx_for(row, "Main")
            sides = 2 if row["movement_type"] == "unilateral" else 1
            tempo = TEMPO_SECONDS_PER_REP if "tempo" in rx["reps"] else SECONDS_PER_REP
            return duration(row, "Main") - max(0, rx["target_reps"] - minimum_reps) * rx["sets"] * sides * tempo

        retained_names = set()
        if sum(duration(row, "Main") for row in retained) <= main_budget:
            for row in retained:
                if try_add(row, enforce_variety=False):
                    retained_names.add(row["exercise_name"])
        else:
            # If all retained exercises cannot fit even at the starting target,
            # retain the largest feasible subset rather than exceed the limit.
            if sum(minimum_cost(row) for row in retained) > main_budget:
                retained.sort(key=minimum_cost)
            for pos, row in enumerate(retained):
                reserve = min(sum(minimum_cost(r) for r in retained[pos + 1:]),
                              max(0, main_budget - state["time"] - minimum_cost(row)))
                if try_add(row, enforce_variety=False, allow_rep_fit=True, reserve=reserve):
                    retained_names.add(row["exercise_name"])

        missing = [name for name in dict.fromkeys(prior_names) if name not in retained_names]
        for name in missing:
            swap = swaps.get(name)
            if swap in eligible.index and try_add(eligible.loc[swap], enforce_variety=False, allow_rep_fit=True):
                continue
            if name in eligible.index and try_add(eligible.loc[name], enforce_variety=False, allow_rep_fit=True):
                continue
            if name not in previous_by_name.index:
                continue

            old = previous_by_name.loc[name]
            same_category = candidates[candidates["exercise_category"] == old["exercise_category"]]
            cluster = old["cluster_id"]
            same_group = same_category[same_category["major_muscle_group"] == old["major_muscle_group"]]
            same_cluster = same_group[same_group["cluster_id"] == cluster]
            same_target = same_group[same_group["target_muscle"] == old["target_muscle"]]
            alternatives = pd.concat([same_cluster[same_cluster["cluster_id"] >= 0], same_target, same_group])
            for _, row in alternatives.drop_duplicates("exercise_name").iterrows():
                if try_add(row, enforce_variety=False, allow_rep_fit=True):
                    break
            else:
                planning_notes.append(f"{day}: no eligible, time-fitting same-muscle substitute for {name}.")

        # Reserve a finisher only after retaining and replacing prior main exercises.
        # For a fresh session, leave space for at least one exercise from its focus.
        finisher_row, finisher_rx = None, None
        minimum_main = 0 if chosen else min(
            (duration(row, "Main") for row in today_rows), default=total_budget + 1)
        chosen_names = {item["row"]["exercise_name"] for item in chosen}
        for _, row in finisher_pool.iterrows():
            cost = duration(row, "Finisher")
            if row["exercise_name"] not in chosen_names and state["time"] + minimum_main + cost <= total_budget:
                finisher_row, finisher_rx = row, rx_for(row, "Finisher")
                main_budget -= cost
                break

        unilateral_today = today_pool[today_pool["movement_type"] == "unilateral"]
        for enforce in (True, False):
            for _, row in unilateral_today.iterrows():
                if unilateral_count() >= MIN_UNILATERAL_PER_SESSION:
                    break
                try_add(row, enforce)

        for muscle_group in session["groups"]:
            if state["time"] >= main_budget:
                break
            if any(item["row"]["major_muscle_group"] == muscle_group for item in chosen):
                continue
            for _, row in resistance_pool[resistance_pool["major_muscle_group"] == muscle_group].iterrows():
                if try_add(row, True):
                    break

        for enforce in (True, False):
            for row in today_rows:
                if len(chosen) >= main_cap or state["time"] >= main_budget:
                    break
                try_add(row, enforce)

        if not chosen:
            # Use the full main budget before declaring the session infeasible.
            finisher_row, finisher_rx = None, None
            main_budget = total_budget
            for _, row in resistance_pool.iterrows():
                if len(chosen) >= main_cap:
                    break
                try_add(row, enforce_variety=False, allow_rep_fit=True)
        if not chosen:
            planning_notes.append(f"{day} was omitted because no main exercise fit your current settings, feedback, and time limit.")
            previous_muscles = set()
            continue
        if len(chosen) < len(prior_names):
            planning_notes.append(f"{day} has a shorter main block because fewer eligible exercises fit the session time.")

        ordered_main = sorted(chosen, key=lambda item: 0 if bool(item["row"]["is_compound"]) else 1)

        trained_groups = []
        for item in ordered_main:
            if str(item["row"]["exercise_category"]).lower() == "resistance":
                group = item["row"]["major_muscle_group"]
                if group not in trained_groups:
                    trained_groups.append(group)
        if not trained_groups:
            trained_groups = list(session["groups"])

        in_session = {item["row"]["exercise_name"] for item in ordered_main}
        if finisher_row is not None:
            in_session.add(finisher_row["exercise_name"])
        warmups = pick_support_exercises(
            candidates[candidates["exercise_category"] == "mobility"],
            trained_groups, WARMUP_SECONDS, "Warm-up", in_session, rx_for)
        cooldowns = pick_support_exercises(
            candidates[candidates["exercise_category"] == "flexibility"],
            trained_groups, COOLDOWN_SECONDS, "Cooldown", in_session, rx_for)

        session_focus = session["label"]
        current_muscles = set()
        for row, rx in warmups:
            rows_out.append(build_plan_row(row, rx, day, session_focus, "Warm-up"))
            used.add(row["exercise_name"])
        for item in ordered_main:
            row, rx = item["row"], item["rx"]
            rows_out.append(build_plan_row(row, rx, day, session_focus, "Main"))
            used.add(row["exercise_name"])
            if str(row["exercise_category"]).lower() == "resistance":
                muscle = str(row["target_muscle"]).lower()
                current_muscles.add(muscle)
                muscle_usage[muscle] = muscle_usage.get(muscle, 0) + 1
        if finisher_row is not None:
            rows_out.append(build_plan_row(finisher_row, finisher_rx, day, session_focus, "Finisher"))
            used.add(finisher_row["exercise_name"])
        for row, rx in cooldowns:
            rows_out.append(build_plan_row(row, rx, day, session_focus, "Cooldown"))
            used.add(row["exercise_name"])
        previous_muscles = current_muscles

    plan = pd.DataFrame(rows_out)
    if planning_notes:
        plan.attrs["planning_notes"] = planning_notes
    return plan


def _backend_profile():
    p = st.session_state.profile
    return {
        "age": p.get("age"),
        "fitness_goal": p.get("goal"),
        "workout_location": p.get("location"),
        "available_equipment": p.get("equipment") or [],
        "preferred_days_per_week": p.get("days"),
        "session_duration_minutes": p.get("duration"),
        "self_rated_fitness_level": p.get("level"),
        "progression": st.session_state.progression,
        "limited_dumbbell_weight": bool(p.get("limited_dumbbell_weight", False)),
        "blacklisted_exercises": st.session_state.blacklisted_exercises,
        "blacklisted_patterns": st.session_state.blacklisted_patterns,
    }


def generate_plan(keep=None):
    """Glue: translate the UI profile for the engine and run the whole pipeline."""
    backend_profile = _backend_profile()
    f = st.session_state.feedback
    safe_exercises = safety_filter(exercise_kb, backend_profile)
    ranked_exercises = rank_exercises(safe_exercises, backend_profile, f)
    return assemble_weekly_plan(ranked_exercises, backend_profile, f, keep)


# =============================================================================
# JOINT-PAIN BLACKLIST
# =============================================================================
def blacklist_exercise(name):
    """Permanently ban an exercise AND similar ones (same joint action + same muscle group)."""
    st.session_state.blacklisted_exercises.add(name.lower())
    match = exercise_kb[exercise_kb["exercise_name"].str.lower() == name.lower()]
    if match.empty:
        return 0
    action, group = match.iloc[0]["joint_action"], match.iloc[0]["major_muscle_group"]
    if action == "other":
        return 0
    st.session_state.blacklisted_patterns.add((action, group))
    similar = exercise_kb[(exercise_kb["joint_action"] == action) & (exercise_kb["major_muscle_group"] == group)]
    return max(0, len(similar) - 1)


def purge_blacklisted(plan_df, rated_days):
    """After a Joint Pain report, rebuild unrated days without the banned exercises."""
    fresh = generate_plan(keep=plan_df)
    kept = plan_df[plan_df["Day"].isin(rated_days)]
    rebuilt = fresh if fresh.empty else fresh[~fresh["Day"].isin(rated_days)]
    if rebuilt.empty:
        return kept.copy(), ["No eligible sessions could be rebuilt for the remaining days."]
    combined = pd.concat([kept, rebuilt], ignore_index=True)
    combined["_order"] = combined["Day"].map(WEEKDAYS.index)
    combined = combined.sort_values("_order", kind="stable").drop(columns="_order").reset_index(drop=True)
    combined.attrs.update(fresh.attrs)
    return combined, ["Your remaining days were rebuilt without those exercises."] if not rebuilt.empty else []


# =============================================================================
# PROGRESSIVE OVERLOAD ENGINE (INCLUDING FIXED / LIMITED DUMBBELL PROGRESSION)
# =============================================================================
def parse_prescribed_reps(reps_text):
    """Extracts the integer rep target from strings like '7 reps', '10 reps per side', or '7 reps · 3-1-1-0 tempo'."""
    m = re.search(r"(\d+)\s*rep", str(reps_text).lower())
    return int(m.group(1)) if m else None


def normalise_set_reps(value, sets, target):
    """Migrate older single-rep drafts and retain individual set entries."""
    values = list(value) if isinstance(value, list) else [value] * sets
    return (values + [target] * sets)[:sets]


def progression_reps(values):
    """Use the lowest completed set; missing entries cannot trigger progression."""
    if not values or any(v is None for v in values):
        return None
    return min(int(v) for v in values)


def find_harder_unilateral_variation(exercise_name, profile):
    """Finds a harder unilateral or +1 difficulty variation in `exercise_kb` for Tier 3 fixed-dumbbell swaps."""
    match = exercise_kb[exercise_kb["exercise_name"].str.lower() == exercise_name.strip().lower()]
    if match.empty:
        return None
    row = match.iloc[0]
    muscle_group = row["major_muscle_group"]
    joint_action = row["joint_action"]
    cluster_id = int(row["cluster_id"])
    curr_rank = LEVEL_RANK.get(str(row["difficulty_level"]).lower(), 1)
    max_rank = effective_level_rank(_backend_profile())

    allowed_equip = {str(x).strip().lower() for x in (profile.get("equipment") or [])} | {"bodyweight"}
    location = str(profile.get("location", "Home")).strip().lower()
    banned_names = {str(x).lower() for x in st.session_state.blacklisted_exercises}
    banned_patterns = set(st.session_state.blacklisted_patterns)
    unavailable = {name.casefold() for name, tags in st.session_state.feedback.items()
                   if tags.get(TAG_TOO_HEAVY, 0) > 0}
    if not st.session_state.weekly_plan.empty:
        unavailable.update(st.session_state.weekly_plan["Exercise"].str.casefold())

    pool = exercise_kb[
        (exercise_kb["exercise_category"] == "resistance")
        & (exercise_kb["major_muscle_group"] == muscle_group)
        & (exercise_kb["exercise_name"].str.lower() != exercise_name.strip().lower())
        & (~exercise_kb["exercise_name"].str.casefold().isin(unavailable))
        & (exercise_kb["equipment_needed"].isin(allowed_equip))
        & (exercise_kb["difficulty_level"].map(LEVEL_RANK).fillna(3) <= max_rank)
        & (exercise_kb["location_suitability"].apply(lambda places: location in [str(p).lower() for p in places]))
    ].copy()
    pool = pool[~blacklist_mask(pool, banned_names, banned_patterns)]
    if int(profile.get("age") or 0) >= SENIOR_AGE:
        pool = pool[~pool["exercise_name"].str.lower().str.contains("jump|plyometric", regex=True)]
    if pool.empty:
        return None

    # Score candidates: strongly prefer unilateral variations (doubles relative load per limb),
    # then same joint_action / cluster_id, then higher difficulty tier.
    pool["is_unilateral"] = (pool["movement_type"] == "unilateral").astype(int)
    pool["same_action"] = (pool["joint_action"] == joint_action).astype(int)
    pool["same_cluster"] = ((pool["cluster_id"] == cluster_id) & (cluster_id >= 0)).astype(int)
    pool["harder_level"] = (pool["difficulty_level"].map(LEVEL_RANK).fillna(1) > curr_rank).astype(int)

    # A unilateral upgrade stays within the permitted difficulty and muscle group.
    upgraded = pool[(pool["is_unilateral"] == 1) &
                    ((row["movement_type"] != "unilateral") | (pool["harder_level"] == 1))]
    if upgraded.empty:
        return None

    upgraded = upgraded.sort_values(
        by=["is_unilateral", "same_action", "same_cluster", "harder_level"],
        ascending=[False, False, False, False],
    )
    return str(upgraded.iloc[0]["exercise_name"])


def update_fixed_dumbbell_exercise(prog, exercise_name, recommended_reps, actual_reps, day_difficulty, profile):
    """Record feedback for one weekly update; repeated sessions cannot stack increments."""
    if not profile.get("limited_dumbbell_weight", False):
        return f"{exercise_name}: standard weekly progression applies."
    weight = st.session_state.weights.get(exercise_name)
    if weight is None or weight < float(profile.get("max_dumbbell_kg", 10.0)) - 0.01:
        return f"{exercise_name}: fixed-weight progression requires a logged load at the configured limit."
    pending = prog.setdefault("pending_fixed_feedback", {})
    pending.setdefault(exercise_name, []).append({
        "recommended": int(recommended_reps), "actual": int(actual_reps),
        "rating": day_difficulty,
    })
    return f"{exercise_name}: Reps saved. Your target will be reviewed at the end of the week."


def commit_fixed_dumbbell_feedback(prog, ratings, profile):
    """Apply one conservative update per exercise, with Too Hard taking weekly priority."""
    pending = prog.pop("pending_fixed_feedback", {}) or {}
    prog["pending_fixed_feedback"] = {}
    messages = []
    ss = st.session_state
    banned = ss.blacklisted_exercises
    patterns = ss.blacklisted_patterns
    for name, observations in pending.items():
        if not observations:
            continue
        match = exercise_kb[exercise_kb["exercise_name"] == name]
        if (match.empty or name.lower() in banned or
            bool(blacklist_mask(match, banned, patterns).any()) or
            ss.feedback.get(name, {}).get(TAG_TOO_HEAVY, 0) > 0):
            continue
        # The lowest completed rep count provides a conservative basis if repeated.
        rec = min(o["recommended"] for o in observations)
        actual = min(o["actual"] for o in observations)
        exercise_ratings = [o["rating"] for o in observations]
        rating = ("Too Hard" if "Too Hard" in ratings or "Too Hard" in exercise_ratings
                  else "Moderate" if "Moderate" in ratings or "Moderate" in exercise_ratings
                  else "Too Easy" if all(r == "Too Easy" for r in exercise_ratings) else "Perfect")
        messages.append(_apply_fixed_dumbbell_feedback(prog, name, rec, actual, rating, profile))
    return messages


def _apply_fixed_dumbbell_feedback(prog, exercise_name, recommended_reps, actual_reps, day_difficulty, profile):
    """
    Adapts a single dumbbell exercise when the user cannot add more weight (or beats target reps):
      - Example: recommended_reps = 7, actual_reps = 10 -> sets next target
        to 8 reps ('Perfect') or 9 reps ('Too Easy'), climbing safely toward 15/20 ceiling.
      - Hitting ceiling (15 compound / 20 isolation) for 2 weeks -> activates 3-1-1-0 tempo
        and resets target reps back to starting reps (e.g., 7).
      - Hitting ceiling again WITH tempo active -> swaps to a harder unilateral exercise in the
        same muscle group and resets tempo & reps to starting reps.
    """
    match = exercise_kb[exercise_kb["exercise_name"].str.lower() == exercise_name.strip().lower()]
    is_compound = bool(match.iloc[0]["is_compound"]) if not match.empty else True
    ceiling = fixed_db_rep_ceiling(is_compound)

    level_rank = LEVEL_RANK.get(str(profile.get("level", "Beginner")).lower(), 1)
    user_goal = goal_key(str(profile.get("goal", "General Fitness")).lower().replace(" ", "_"))
    base_low, _, _ = rep_limits(user_goal, level_rank)
    start_reps = min(base_low, recommended_reps)

    states = prog.setdefault("exercise_states", {})
    state = states.setdefault(
        exercise_name,
        {
            "target_reps": recommended_reps,
            "tempo_active": False,
            "ceiling_hits": 0,
            "tier": 1,
            "note": "Baseline established.",
        },
    )
    tempo_active = bool(state.get("tempo_active", False))
    ceiling_hits = int(state.get("ceiling_hits", 0))

    # 1. Safety regression on "Too Hard" or significant rep shortfall
    if day_difficulty == "Too Hard" or actual_reps < max(start_reps - 1, recommended_reps - 1):
        state["ceiling_hits"] = 0
        if tempo_active:
            state["tempo_active"] = False
            state["tier"] = 1
            state["target_reps"] = recommended_reps
            msg = f"{exercise_name}: Return to normal-speed reps. Keep the target at {recommended_reps}."
        else:
            new_reps = max(start_reps, min(recommended_reps, actual_reps) - 1)
            state["target_reps"] = new_reps
            state["tier"] = 1
            msg = f"{exercise_name}: Next week, aim for {new_reps} reps per set."
        state["note"] = msg
        return msg

    # Moderate means hold the previous exercise target, tempo and difficulty.
    # Safety regression above still takes priority if the completed reps are too low.
    if day_difficulty == "Moderate":
        state["ceiling_hits"] = 0
        msg = f"{exercise_name}: Keep your current rep goal and rep speed next week."
        state["note"] = msg
        return msg

    # 2. Rep ceiling reached (15 for compounds, 20 for isolations)
    if recommended_reps >= ceiling and actual_reps >= ceiling:
        ceiling_hits += 1
        state["ceiling_hits"] = ceiling_hits

        # Tier 3: Mastered ceiling WITH tempo active -> Swap to harder unilateral variation
        if tempo_active and ceiling_hits >= FIXED_DB_CEILING_CONFIRM:
            new_name = find_harder_unilateral_variation(exercise_name, profile)
            if new_name:
                prog.setdefault("exercise_swaps", {})[exercise_name] = new_name
                states[new_name] = {
                    "target_reps": start_reps,
                    "tempo_active": False,
                    "ceiling_hits": 0,
                    "tier": 3,
                    "note": f"Upgraded from {exercise_name} after mastering {ceiling} slow-tempo reps.",
                }
                del states[exercise_name]
                msg = f"{exercise_name}: Next week, try {new_name} for {start_reps} reps per set."
                return msg

        # Tier 2: Reached ceiling WITHOUT tempo -> Activate 3-1-1-0 tempo and reset reps to start_reps (e.g., 7)
        if not tempo_active and ceiling_hits >= FIXED_DB_CEILING_CONFIRM:
            state["tempo_active"] = True
            state["tier"] = 2
            state["ceiling_hits"] = 0
            state["target_reps"] = start_reps
            msg = f"{exercise_name}: Next week, do {start_reps} slower reps per set (3 seconds down, 1 second pause, 1 second up)."
            state["note"] = msg
            return msg

        state["target_reps"] = ceiling
        msg = f"{exercise_name}: Keep doing {ceiling} reps per set until the app finds a suitable next step."
        state["note"] = msg
        return msg

    # 3. Outperformed recommended reps (e.g., recommended 7 -> user did 10) -> Capped rep ladder climb
    if actual_reps > recommended_reps:
        state["ceiling_hits"] = 0
        step = FIXED_DB_MAX_REP_JUMP if day_difficulty == "Too Easy" else 1
        new_reps = min(recommended_reps + step, ceiling)
        state["target_reps"] = new_reps
        state["tier"] = 2 if tempo_active else 1
        msg = f"{exercise_name}: Great work. Next week, aim for {new_reps} reps per set with the same weight."
        state["note"] = msg
        return msg

    # 4. Matched target reps cleanly -> +1 or +2 rep progression
    if actual_reps == recommended_reps:
        state["ceiling_hits"] = 0
        step = FIXED_DB_MAX_REP_JUMP if day_difficulty == "Too Easy" else 1
        new_reps = min(recommended_reps + step, ceiling)
        state["target_reps"] = new_reps
        state["tier"] = 2 if tempo_active else 1
        msg = f"{exercise_name}: Next week, aim for {new_reps} reps per set with the same weight."
        state["note"] = msg
        return msg

    # 5. Slightly below target (e.g., target 11, completed 10) -> Hold steady to consolidate
    state["ceiling_hits"] = 0
    state["target_reps"] = recommended_reps
    msg = f"{exercise_name}: Keep your target at {recommended_reps} reps per set next week."
    state["note"] = msg
    return msg


def apply_progress(prog, step, label, rep_span, bodyweight_span, can_unlock=True):
    prog["bodyweight_reps"] = min(bodyweight_span, prog["bodyweight_reps"] + step)
    if prog["reps_bump"] >= rep_span:
        prog["reps_bump"] = 0
        prog["weight_stage"] += 1
        message = (f"{label}. You reached your rep goal. Next week, try a slightly heavier weight "
                   "if you can lift it safely, and start with fewer reps.")
        if can_unlock and prog["difficulty_bump"] < MAX_DIFFICULTY_BUMP:
            prog["difficulty_bump"] += 1
            message += " Harder exercises may now be added to your plan."
        return message, True
    added = min(step, rep_span - prog["reps_bump"])
    prog["reps_bump"] += added
    return (f"{label}. Next week, do {added} more rep{'s' if added != 1 else ''} per set "
            "where possible. Keep the same weight."), False


def apply_too_hard(prog):
    if prog["reps_bump"] > 0 or prog["bodyweight_reps"] > 0:
        prog["reps_bump"] = max(0, prog["reps_bump"] - 1)
        prog["bodyweight_reps"] = max(0, prog["bodyweight_reps"] - 1)
        return "Too Hard. Do 1 fewer rep per set next week, if possible."
    if prog["difficulty_bump"] > 0:
        prog["difficulty_bump"] -= 1
        return "Too Hard. Next week, return to your original exercise level."
    return "Too Hard. Keep your starting reps and use a lighter weight next week."


def evaluate_week(prog, ratings, rep_span, bodyweight_span, can_unlock=True):
    if not ratings:
        return ["No sessions were rated this week, so nothing changed."], False
    if "Too Hard" in ratings:
        return [apply_too_hard(prog)], False
    if "Moderate" in ratings:
        return ["Moderate. Keep your rep goals and weights the same next week."], False
    if "Too Easy" in ratings:
        message, weight_up = apply_progress(prog, EASY_REP_STEP, "Too Easy", rep_span, bodyweight_span, can_unlock)
    else:
        message, weight_up = apply_progress(prog, PERFECT_REP_STEP, "Perfect", rep_span, bodyweight_span, can_unlock)
    return [message], weight_up


def finish_week():
    week = st.session_state.week_number
    profile = st.session_state.profile
    prog = st.session_state.progression
    level_rank = LEVEL_RANK.get(str(profile.get("level", "Beginner")).lower(), 1)
    user_goal = goal_key(str(profile.get("goal", "General Fitness")).lower().replace(" ", "_"))
    low, top_weighted, top_bodyweight = rep_limits(user_goal, level_rank)
    can_unlock = level_rank + prog["difficulty_bump"] < 3
    bump_before = prog["difficulty_bump"]
    last_plan = st.session_state.weekly_plan
    ratings = list(st.session_state.week_feedback.values())
    messages, weight_up = evaluate_week(prog, ratings,
                                        top_weighted - low, top_bodyweight - low, can_unlock)
    if ratings:
        messages.extend(commit_fixed_dumbbell_feedback(prog, ratings, profile))
    else:
        prog["pending_fixed_feedback"] = {}
    if weight_up and not profile.get("limited_dumbbell_weight"):
        prog["weight_up_week"] = week + 1
    if profile.get("limited_dumbbell_weight") and weight_up:
        messages[0] = ("You reached your rep goal. Follow your fixed-dumbbell targets next week. "
                       "You do not need heavier dumbbells.")
    for message in messages:
        prog["history"].append(f"Week {week}: {message}")
    st.session_state.week_number += 1
    st.session_state.week_feedback = {}
    st.session_state.skipped_days = []
    st.session_state.weight_drafts = {}
    st.session_state.rep_drafts = {}
    same_level = prog["difficulty_bump"] == bump_before
    st.session_state.weekly_plan = generate_plan(keep=last_plan if same_level else None)
    return messages


def save_weight(exercise, kg):
    week = st.session_state.week_number
    st.session_state.weights[exercise] = kg
    log = [e for e in st.session_state.weight_log if not (e["week"] == week and e["exercise"] == exercise)]
    log.append({"week": week, "exercise": exercise, "kg": kg})
    st.session_state.weight_log = log


def record_tag(name, tag):
    counts = st.session_state.feedback.setdefault(name, {})
    counts[tag] = counts.get(tag, 0) + 1


# =============================================================================
# PERSISTENT STORAGE (nickname + PIN login, Supabase)
# =============================================================================
PIN_ITERATIONS = 200_000

PERSISTED_KEYS = ["profile", "feedback", "weekly_plan", "completed_workouts", "progression",
                  "week_number", "week_feedback", "session_log",
                  "blacklisted_exercises", "blacklisted_patterns",
                  "weights", "weight_drafts", "weight_log", "actual_reps", "rep_drafts",
                  "skipped_days", "skip_log", "weight_units"]


@st.cache_resource
def _supabase_client():
    from supabase import create_client
    return create_client(st.secrets["SUPABASE_URL"], st.secrets["SUPABASE_KEY"])


def get_supabase():
    try:
        return _supabase_client()
    except Exception:
        return None


def storage_ready():
    return get_supabase() is not None


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _hash_pin(pin, salt):
    return hashlib.pbkdf2_hmac("sha256", pin.encode(), bytes.fromhex(salt), PIN_ITERATIONS).hex()


def db_create_user(nickname, pin):
    sb = get_supabase()
    taken = sb.table("users").select("id").eq("nickname", nickname).execute().data
    if taken:
        return None, "That nickname is already taken. Please choose another one."
    salt = secrets.token_hex(16)
    try:
        rows = sb.table("users").insert({
            "nickname": nickname, "pin_salt": salt, "pin_hash": _hash_pin(pin, salt),
            "consent_at": _now(), "created_at": _now(),
        }).execute().data
    except Exception as error:
        if "23505" in str(error) or "duplicate" in str(error).lower():
            return None, "That nickname is already taken. Please choose another one."
        raise
    return rows[0]["id"], None


def db_check_login(nickname, pin):
    rows = (get_supabase().table("users").select("id, pin_salt, pin_hash")
            .eq("nickname", nickname).execute().data)
    if rows and secrets.compare_digest(_hash_pin(pin, rows[0]["pin_salt"]), rows[0]["pin_hash"]):
        return rows[0]["id"]
    return None


def db_save_state(user_id, state_json):
    sb = get_supabase()
    sb.table("user_state").upsert({
        "user_id": user_id, "state_json": json.loads(state_json), "updated_at": _now(),
    }, on_conflict="user_id").execute()
    ratings = [{"user_id": user_id, "week": e.get("week"), "day": e.get("day"),
                "difficulty": e.get("difficulty"), "rating": e.get("rating"),
                "notes": str(e.get("notes", "")), "saved_at": _now()}
               for e in st.session_state.session_log]
    if ratings:
        sb.table("session_ratings").upsert(ratings, on_conflict="user_id,week,day").execute()


def db_load_state(user_id):
    rows = get_supabase().table("user_state").select("state_json").eq("user_id", user_id).execute().data
    if not rows:
        return None
    data = rows[0]["state_json"]
    return json.loads(data) if isinstance(data, str) else data


def db_log_feedback(user_id, nickname, entry):
    get_supabase().table("workout_feedback").insert({
        "user_id": user_id, "username": nickname, "week": entry["week"], "day": entry["day"],
        "rating": entry["rating"], "difficulty": entry["difficulty"], "notes": entry["notes"],
    }).execute()


def serialise_state():
    data = {}
    for key in PERSISTED_KEYS:
        value = st.session_state[key]
        if key == "weekly_plan":
            value = value.to_dict(orient="records")
        elif key == "blacklisted_exercises":
            value = sorted(value)
        elif key == "blacklisted_patterns":
            value = sorted([list(p) for p in value])
        data[key] = value
    data["weekly_plan_notes"] = list(st.session_state.weekly_plan.attrs.get("planning_notes", []))
    return json.dumps(data, sort_keys=True, default=str)


def restore_state(data):
    for key in PERSISTED_KEYS:
        if key not in data:
            continue
        value = data[key]
        if key == "weekly_plan":
            value = pd.DataFrame(value)
        elif key == "blacklisted_exercises":
            value = set(value)
        elif key == "blacklisted_patterns":
            value = {tuple(p) for p in value}
        elif key == "progression":
            fresh = new_progression()
            value = {**fresh, **{k: v for k, v in value.items() if k in fresh}}
        elif key == "profile":
            value = {**default_profile, **value}
        st.session_state[key] = value
    st.session_state.weekly_plan.attrs["planning_notes"] = list(data.get("weekly_plan_notes") or [])


def reset_to_defaults():
    for key, value in _defaults.items():
        st.session_state[key] = value.copy() if hasattr(value, "copy") else value
    st.session_state.progression = new_progression()
    st.session_state.profile = dict(default_profile)


def autosave():
    user_id = st.session_state.get("user_id")
    if not user_id:
        return
    blob = serialise_state()
    digest = hashlib.sha256(blob.encode()).hexdigest()
    if digest != st.session_state.get("_saved_digest"):
        try:
            db_save_state(user_id, blob)
            st.session_state["_saved_digest"] = digest
        except Exception as error:
            st.warning(f"Could not save your progress right now ({type(error).__name__}). It will retry on your next click.")


@st.dialog("🔐 Account & Progress Sync")
def account_dialog(return_to_relevance=False):
    """Clean modal dialog for sign-in and registration so the home screen stays uncluttered."""
    st.write("Use a nickname and a 4–6 digit PIN (no real name needed) to save your progress across devices.")
    tab_login, tab_register = st.tabs(["Sign in", "Create account"])
    with tab_login:
        nick = st.text_input("Nickname", key="login_nick").strip().lower()
        pin = st.text_input("PIN", type="password", key="login_pin")
        if st.button("Sign in", key="btn_login", type="primary", use_container_width=True):
            try:
                user_id = db_check_login(nick, pin) if nick and pin else None
            except Exception as error:
                st.error(f"Could not reach the database ({type(error).__name__}). Please try again.")
                return
            if user_id is None:
                st.error("Nickname or PIN is incorrect.")
            else:
                reset_to_defaults()
                try:
                    saved = db_load_state(user_id)
                except Exception:
                    saved = None
                if saved:
                    restore_state(saved)
                st.session_state.user_id, st.session_state.nickname = user_id, nick
                st.session_state["_saved_digest"] = None
                st.session_state.flash = ("success", f"Welcome back, {nick}!" + (" Your saved plan has been loaded." if saved else ""))
                if return_to_relevance:
                    # Never overwrite an existing account plan with a guest plan.
                    # If the account has no plan, let the participant create one first.
                    navigate_to("profile" if st.session_state.weekly_plan.empty
                                else next_page_after_plan_creation())
                full_rerun()

    with tab_register:
        nick = st.text_input("Choose a nickname (3–20 letters/numbers)", key="reg_nick").strip().lower()
        pin = st.text_input("Choose a PIN (4–6 digits)", type="password", key="reg_pin")
        consent = st.checkbox(
            "I agree that my nickname, profile answers, workout plan and session ratings are stored by this app "
            "for this final year project. No real name or contact details are collected.",
            key="reg_consent")
        if st.button("Create account", key="btn_register", type="primary", use_container_width=True):
            if not re.fullmatch(r"[a-z0-9_]{3,20}", nick):
                st.error("Nickname must be 3–20 letters, numbers or underscores.")
            elif not re.fullmatch(r"\d{4,6}", pin):
                st.error("PIN must be 4–6 digits.")
            elif not consent:
                st.error("Please tick the consent box to create an account.")
            else:
                try:
                    user_id, error = db_create_user(nick, pin)
                except Exception as exc:
                    user_id, error = None, f"Could not reach the database ({type(exc).__name__}). Please try again."
                if error:
                    st.error(error)
                else:
                    st.session_state.user_id, st.session_state.nickname = user_id, nick
                    st.session_state["_saved_digest"] = None
                    st.session_state.flash = ("success", f"Account created. Signed in as {nick}.")
                    full_rerun()


def account_box():
    """Login / register / guest banner on the home page."""
    if st.session_state.get("user_id"):
        with st.container(border=True):
            st.success(f"Signed in as **{st.session_state.nickname}**. Your progress is saved automatically.")
            if st.button("Log out", use_container_width=True):
                autosave()
                reset_to_defaults()
                st.session_state.user_id = None
                st.session_state.nickname = None
                st.session_state["_saved_digest"] = None
                full_rerun()
        return

    if not storage_ready():
        st.caption("Guest mode active (database not configured). Progress stays active during this session.")
        return

    with st.container(border=True):
        st.write("Want to save your workouts and progression across sessions?")
        if st.button("🔐 Sign In / Create Account (Optional)", use_container_width=True):
            account_dialog()



# =============================================================================
# LAYER B — BLINDED PARTICIPANT RELEVANCE STUDY (separate from workout feedback)
# =============================================================================
RELEVANCE_PROTOCOL = "layer-b-v1"
RELEVANCE_TABLE = "recommendation_relevance"


def build_relevance_sample(kb, profile, feedback, plan, seed):
    """Freeze 8 distinct ranked main-plan movements and 10 other eligible resistance movements."""
    if plan.empty or not {"Section", "Exercise"}.issubset(plan.columns):
        raise ValueError("Create a workout plan before starting this survey.")
    safe = safety_filter(kb, profile)
    safe = safe[safe["exercise_category"].eq("resistance")].copy()
    # Match the plan assembler's overload exclusion as well as the hard safety filter.
    heavy = {str(name).casefold() for name, tags in feedback.items()
             if tags.get(TAG_TOO_HEAVY, 0) > 0}
    safe = safe[~safe["exercise_name"].str.casefold().isin(heavy)]
    main_names = set(plan.loc[plan["Section"].eq("Main"), "Exercise"])
    ranked = rank_exercises(safe, profile, feedback)
    selected = ranked[ranked["exercise_name"].isin(main_names)].drop_duplicates("exercise_name").head(8)
    other = safe[~safe["exercise_name"].isin(main_names)].drop_duplicates("exercise_name")
    if len(selected) != 8 or len(other) < 10:
        raise ValueError(
            f"This profile has {len(selected)} eligible main exercises (up to 8 counted) "
            f"and {len(other)} other eligible resistance exercises. "
            "The study requires at least 8 and 10 respectively. "
            "Please tell the researcher; do not change your real profile just to qualify."
        )
    rng = np.random.default_rng(seed)
    control = other.iloc[rng.choice(len(other), size=10, replace=False)]

    def entry(row, group, rank=None):
        return {
            "exercise": str(row["exercise_name"]),
            "group": group, "rank": rank,
            "target": str(row["target_muscle"]),
            "equipment": str(row["equipment_needed"]),
            "difficulty": str(row["difficulty_level"]),
            "instructions": str(row["instructions"]),
            "image_1": str(row.get("image_1", "") or ""),
            "image_2": str(row.get("image_2", "") or ""),
        }

    items = [entry(row, "recommended", rank)
             for rank, (_, row) in enumerate(selected.iterrows(), start=1)]
    items += [entry(row, "random") for _, row in control.iterrows()]
    rng.shuffle(items)
    for position, item in enumerate(items, start=1):
        item["position"] = position
    return items


@st.cache_resource
def _research_client():
    from supabase import create_client
    # The research table deliberately has no public/anon policy.
    # A server-side service-role/secret key is required; never send it to the browser.
    key = st.secrets.get("SUPABASE_RESEARCH_KEY") or st.secrets["SUPABASE_KEY"]
    return create_client(st.secrets["SUPABASE_URL"], key)


def load_relevance_record(user_id):
    rows = (_research_client().table(RELEVANCE_TABLE).select("*")
            .eq("user_id", user_id).eq("protocol", RELEVANCE_PROTOCOL).execute().data)
    return rows[0] if rows else None


def start_relevance_record(user_id):
    profile = _backend_profile()
    seed = secrets.randbits(32)
    items = build_relevance_sample(exercise_kb, profile, st.session_state.feedback,
                                   st.session_state.weekly_plan, seed)
    snapshot = {key: profile.get(key) for key in (
        "age", "fitness_goal", "workout_location", "available_equipment",
        "preferred_days_per_week", "session_duration_minutes", "self_rated_fitness_level")}
    snapshot["week"] = st.session_state.week_number
    snapshot["study_adult_confirmed"] = True
    # Ignore a concurrent duplicate rather than replacing the sample.
    (_research_client().table(RELEVANCE_TABLE).upsert(
        {"user_id": user_id, "protocol": RELEVANCE_PROTOCOL, "seed": seed,
         "profile": snapshot, "items": items},
        on_conflict="user_id,protocol", ignore_duplicates=True).execute())
    return load_relevance_record(user_id)


def submit_relevance_record(user_id, answers):
    if len(answers) != 18 or any(a not in ("Yes", "No") for a in answers):
        raise ValueError("Answer every exercise with Yes or No.")
    (_research_client().table(RELEVANCE_TABLE)
     .update({"answers": [a == "Yes" for a in answers], "submitted_at": _now()})
     .eq("user_id", user_id).eq("protocol", RELEVANCE_PROTOCOL)
     .is_("submitted_at", "null").execute())
    return load_relevance_record(user_id)


def next_page_after_plan_creation():
    """Offer the survey on any unrated first-week plan, including regenerated plans."""
    state = st.session_state
    if (state.weekly_plan.empty or state.week_number != 1 or state.completed_workouts
            or state.week_feedback or state.skipped_days):
        return "plan"
    user_id = state.get("user_id")
    if not user_id:
        # Guests can register on the survey screen, or skip it.
        return "relevance"
    try:
        record = load_relevance_record(user_id)
    except Exception:
        # Show a clear, skippable survey setup error instead of silently bypassing it.
        return "relevance"
    if record and record.get("submitted_at"):
        return "plan"
    return "relevance"



def navigation_scroll_signature(state):
    """Identify a visible page, including the active workout day and week."""
    page = state.get("page", "home")
    if page == "plan":
        plan = state.get("weekly_plan", pd.DataFrame())
        scheduled = ordered_workout_days(plan)
        finished = set(state.get("week_feedback", {})) | set(state.get("skipped_days", []))
        day = next((d for d in scheduled if d not in finished), None)
        return (page, state.get("user_id"), state.get("week_number", 1), day)
    return (page, state.get("user_id"))


def should_scroll_to_top(state):
    """Consume a page/day change once; do not reset on normal widget reruns."""
    signature = navigation_scroll_signature(state)
    changed = state.get("_last_scroll_signature") != signature
    state["_last_scroll_signature"] = signature
    return changed


SCROLL_TO_TOP_HTML = """
<script>
(() => {
  // Run inside Streamlit's own HTML iframe; touch only the app's scroll containers.
  // If the browser prevents parent access, leave the user's scrolling alone.
  try {
    const host = window.parent;
    const doc = host.document;
    let cancelled = false;
    const userEvents = ["touchstart", "wheel", "pointerdown", "keydown"];
    const cancel = () => { cancelled = true; };
    const options = {capture: true, passive: true};
    userEvents.forEach(name => doc.addEventListener(name, cancel, options));

    const reset = () => {
      if (cancelled || !window.frameElement || !window.frameElement.isConnected) return;
      const targets = new Set([
        doc.scrollingElement, doc.documentElement, doc.body,
        ...doc.querySelectorAll('[data-testid="stMain"], [data-testid="stAppViewContainer"], [data-testid="stMainBlockContainer"], main, section.main')
      ]);
      // Support additional wrapping scroll containers in different Streamlit versions.
      const appMain = doc.querySelector('[data-testid="stMainBlockContainer"], [data-testid="stMain"], main');
      for (let node = appMain; node; node = node.parentElement) {
        if (node.scrollHeight > node.clientHeight) targets.add(node);
      }
      for (const node of targets) {
        if (!node) continue;
        if (typeof node.scrollTo === "function") {
          try { node.scrollTo({top: 0, left: 0, behavior: "instant"}); }
          catch (_) { node.scrollTop = 0; }
        } else { node.scrollTop = 0; }
      }
      try { host.scrollTo({top: 0, left: 0, behavior: "instant"}); }
      catch (_) { host.scrollTo(0, 0); }
    };
    reset();
    // Retry briefly to allow the newly rendered page to settle, then stop.
    window.requestAnimationFrame(reset);
    [100, 240, 400].forEach(ms => window.setTimeout(reset, ms));
    window.setTimeout(() => {
      userEvents.forEach(name => doc.removeEventListener(name, cancel, options));
    }, 450);
  } catch (_) {
    // Scrolling is a convenience; it must never break the workout or survey.
  }
})();
</script>
"""


def apply_navigation_scroll():
    """Render a zero-height, one-shot scroll helper on full page/day changes only."""
    changed = should_scroll_to_top(st.session_state)
    # Keep a stable placeholder position on each full rerun so regular widget
    # updates do not shift the subsequent layout.
    placeholder = st.empty()
    if changed:
        try:
            import streamlit.components.v1 as components
            with placeholder.container():
                # Different HTML even for consecutive page changes ensures the
                # iframe reloads; do not inject JavaScript during input reruns.
                nonce = secrets.token_hex(8)
                components.html(SCROLL_TO_TOP_HTML + f"<!-- {nonce} -->",
                                height=0, width=0, scrolling=False)
        except Exception:
            # No impact on the application if components are unavailable.
            pass


# =============================================================================
# 3. UI PAGES
# =============================================================================
def page_relevance():
    if st.button("⬅ Back to Home", key="relevance_home", use_container_width=True):
        navigate_to("home")
        full_rerun()
    st.title("Exercise Suitability Survey")
    st.caption("Research study • 18 exercises")
    if not st.session_state.weekly_plan.empty:
        st.caption("This survey is optional. You can skip it and continue to your workout.")
        if st.button("Continue to workout plan / Skip survey", key="relevance_skip",
                     use_container_width=True):
            navigate_to("plan")
            full_rerun()
    user_id = st.session_state.get("user_id")
    if not user_id:
        st.info("Create an account or sign in to save your 18 survey answers. You can also skip the survey.")
        if storage_ready():
            if st.button("Sign in / Create account", key="relevance_account",
                         type="primary", use_container_width=True):
                account_dialog(return_to_relevance=True)
        else:
            st.warning("Account storage is unavailable. Please ask the researcher to check the database setup.")
        return
    try:
        record = load_relevance_record(user_id)
    except Exception:
        st.error("The survey could not connect to its research table. Ask the researcher to check "
                 "that relevance_schema.sql has been run and that the server-side research key is configured.")
        return
    if record and record.get("submitted_at"):
        st.success("Thank you! Your answers have been saved. You only need to complete this survey once.")
        return
    if record is None:
        if st.session_state.weekly_plan.empty:
            st.info("Create your workout plan first, then return to this survey.")
            return
        if (st.session_state.week_number != 1 or st.session_state.completed_workouts
                or st.session_state.week_feedback or st.session_state.skipped_days):
            st.info("This study uses your first workout plan before any workouts or skipped sessions. "
                    "Please contact the researcher if you have already started training.")
            return
        st.success("Your workout plan is ready! Complete this optional survey before viewing it.")
        st.write("Review the exercises and tell us if each is suitable for you, based on your goal, "
                 "experience, available equipment and comfort. You do not need to perform any exercise.")
        st.caption("Your answers are saved for the research study under your account ID. "
                   "They will not change your workout plan or progression.")
        eligible = st.checkbox("I confirm that I am 18 years old or above.",
                               key=f"relevance_adult_confirmed_{user_id}")
        consent = st.checkbox("I agree to participate in this exercise suitability survey.",
                              key=f"relevance_adult_consent_{user_id}")
        if st.button("Start survey", type="primary", disabled=not (eligible and consent),
                     use_container_width=True):
            try:
                record = start_relevance_record(user_id)
            except ValueError as err:
                st.warning(str(err))
                return
            except Exception:
                st.error("Could not start the survey. Please try again or contact the researcher.")
                return
        else:
            return
    if not record or len(record.get("items", [])) != 18:
        st.error("The survey could not be loaded. Please contact the researcher.")
        return

    st.write("For each exercise, select **Yes** if you think it suits you or **No** if it does not. "
             "There are no right or wrong answers. You do not need to try the exercises.")
    with st.form(f"relevance_form_{user_id}", clear_on_submit=False):
        answers = []
        for item in record["items"]:
            pos = item["position"]
            with st.container(border=True):
                st.subheader(f"{pos}. {item['exercise']}")
                st.caption(f"Target: {item['target'].title()} · Equipment: {item['equipment'].title()} "
                           f"· Level: {item['difficulty'].title()}")
                # Identical presentation for both groups; no score or source shown.
                photos = [(item.get("image_1"), "Start position"), (item.get("image_2"), "End position")]
                cols = st.columns(2)
                for col, (url, label) in zip(cols, photos):
                    if url and url.startswith(("https://", "http://")):
                        with col:
                            st.image(url, caption=label, width=150)
                if not any(url and url.startswith(("https://", "http://")) for url, _ in photos):
                    st.caption("Photos unavailable. Please read the instructions.")
                with st.expander("How to do this exercise"):
                    st.write(item["instructions"])
                answers.append(st.radio("Is this exercise suitable for me?", ["Yes", "No"],
                                        index=None, horizontal=True,
                                        key=f"relevance_{user_id}_{record['seed']}_{pos}"))
        submitted = st.form_submit_button("Submit all 18 answers", type="primary",
                                          use_container_width=True)
    if submitted:
        if any(a is None for a in answers):
            st.warning("Please answer all 18 exercises before submitting.")
            return
        try:
            saved = submit_relevance_record(user_id, answers)
            if saved and saved.get("submitted_at"):
                st.session_state.flash = ("success", "Thank you! Your survey answers have been saved.")
                navigate_to("home" if st.session_state.weekly_plan.empty else "plan")
                full_rerun()
            else:
                st.error("Your answers were not confirmed saved. Please try again.")
        except Exception:
            st.error("Unable to save your answers. Please try again; do not close this page yet.")


def page_home():
    # Hero Card
    with st.container(border=True):
        st.markdown("<h1 style='text-align: center; margin-bottom: 0.2rem;'>💪 FitRecommend</h1>", unsafe_allow_html=True)
        st.markdown("<h3 style='text-align: center; color: #059669; margin-top: 0;'>Personalized Workout Recommender</h3>", unsafe_allow_html=True)
        st.markdown(
            "<p style='text-align: center; color: #475569;'>Safe, adaptive resistance plans tailored to your goals, "
            "fitness level, and available equipment.</p>",
            unsafe_allow_html=True,
        )

    show_flash()

    # Quick Live Status Snapshot if user already has a plan
    if not st.session_state.weekly_plan.empty:
        scheduled = ordered_workout_days(st.session_state.weekly_plan)
        n_rated = sum(day in st.session_state.week_feedback for day in scheduled)
        n_total = len(scheduled)
        with st.container(border=True):
            c1, c2, c3 = st.columns(3)
            c1.metric("Current Week", f"Week {st.session_state.week_number}")
            c2.metric("This Week", f"{n_rated}/{n_total} Done")
            c3.metric("Total Workouts", st.session_state.completed_workouts)

    # Primary Navigation Actions (Full width on mobile for easy thumb reach)
    if not st.session_state.weekly_plan.empty:
        upcoming = next_workout_day(st.session_state.weekly_plan, st.session_state.week_feedback)
        if upcoming:
            st.caption(f"Next workout: {upcoming}")
        if st.button("📋 View Current Workout Plan", type="primary", use_container_width=True):
            navigate_to('plan')
            full_rerun()
        if st.button("⚙️ Edit My Profile & Regenerate", use_container_width=True):
            navigate_to('profile')
            full_rerun()
    else:
        if st.button("⚡ Create My Workout Plan", type="primary", use_container_width=True):
            navigate_to('profile')
            full_rerun()

    col_a, col_b = st.columns(2)
    with col_a:
        if st.button("📈 My Progress", use_container_width=True):
            navigate_to('progress')
            full_rerun()
    with col_b:
        if st.button("📘 Training Guide", use_container_width=True):
            navigate_to('learn')
            full_rerun()

    if st.button("📝 Exercise Suitability Survey", use_container_width=True):
        navigate_to("relevance")
        full_rerun()

    st.write("")
    account_box()


def page_profile():
    p = st.session_state.profile
    if st.button("⬅ Back to Home"):
        navigate_to('home')
        full_rerun()

    st.title("Create Your Profile")
    st.write("Customize your details below. Tap any option to tailor your workout plan.")

    # Step 1: Personal & Experience
    with st.container(border=True):
        st.subheader("1. About You")
        age = st.number_input("Age", min_value=MIN_AGE, max_value=99, value=max(MIN_AGE, int(p['age'])))
        st.caption(f"Adults {MIN_AGE}+ only. Users aged {SENIOR_AGE}+ automatically get joint-friendly plans without jump exercises and extra recovery rest.")

        levels = ["Beginner", "Intermediate", "Advanced"]
        level = st.pills(
            "Fitness Experience Level",
            options=levels,
            default=p['level'] if p['level'] in levels else "Beginner",
            format_func=lambda x: EXPERIENCE_LABELS[x],
            selection_mode="single",
        ) or p['level']

        goals = ["Muscle Gain", "Weight Loss", "General Fitness", "Strength"]
        goal = st.segmented_control(
            "Main Fitness Goal",
            options=goals,
            default=p['goal'] if p['goal'] in goals else "Muscle Gain",
            selection_mode="single",
        ) or p['goal']

    # Step 2: Environment & Equipment
    with st.container(border=True):
        st.subheader("2. Location & Equipment")
        locations = ["Gym", "Home", "Outdoor"]
        location = st.segmented_control(
            "Workout Location",
            options=locations,
            default=p['location'] if p['location'] in locations else "Gym",
            selection_mode="single",
        ) or p['location']

        equipment_options = equipment_choices(exercise_kb)
        saved = p.get('equipment')
        if "equip_ms" not in st.session_state:
            st.session_state.equip_ms = (list(equipment_options) if saved is None and location == "Gym"
                                         else [e for e in (saved or []) if e in equipment_options])
        elif st.session_state.get("_loc_sig") not in (None, location) and location == "Gym":
            st.session_state.equip_ms = list(equipment_options)
        st.session_state["_loc_sig"] = location

        equipment = st.multiselect(
            "Available Equipment",
            equipment_options,
            key="equip_ms",
            help="Bodyweight exercises are always included automatically."
        )
        if location == "Gym":
            st.caption("All gym equipment is pre-selected. Tap × to remove anything unavailable.")

        has_db_like = any(e.strip().lower() in DUMBBELL_LIKE_EQUIPMENT for e in equipment)
        limited_db = bool(p.get("limited_dumbbell_weight", False))
        max_db_kg = float(p.get("max_dumbbell_kg", 10.0))
        if has_db_like:
            limited_db = st.checkbox(
                "🏋️ Limited / fixed dumbbell weight (cannot easily buy heavier weights)",
                value=limited_db,
                help="Turn this on if you cannot use heavier dumbbells. At your maximum weight, the app uses your weekly feedback to add reps, then slow down the reps, and look for harder one-side-at-a-time exercises.",
            )
            if limited_db:
                max_db_kg = st.number_input(
                    "Heaviest Dumbbell Available (kg)",
                    min_value=1.0,
                    max_value=100.0,
                    value=max_db_kg,
                    step=0.5,
                )
                st.caption(
                    "At your heaviest weight: add reps (up to 15–20), then do slower reps, "
                    "then try a harder exercise using one arm or leg at a time if available."
                )

    # Step 3: Schedule & Session Length
    with st.container(border=True):
        st.subheader("3. Weekly Schedule")
        d_lo, d_hi = days_recommendation(level, goal)
        days_text = _fmt_range(d_lo, d_hi, "days per week") + (" of resistance training" if rec_group(goal) == "weight_loss" else "")
        if st.session_state.get("_days_sig") != (level, goal):
            st.session_state["_days_sig"] = (level, goal)
            st.toast(f"Recommended: {days_text}", icon="📅")

        days = st.slider("Training Days per Week", min_value=2, max_value=6, value=int(np.clip(p['days'], 2, 6)))
        st.info(f"📅 **Recommended for {level} + {goal}:** {days_text}.")
        if not d_lo <= days <= d_hi:
            st.caption(f"You selected {days} days (outside the typical range), and your plan will be customized accordingly.")

        m_lo, m_hi = duration_recommendation(level, goal)
        if st.session_state.get("_dur_sig") != (level, goal, days):
            st.session_state["_dur_sig"] = (level, goal, days)
            st.toast(f"Recommended length: {m_lo}–{m_hi} min", icon="⏱️")

        duration_options = [30, 45, 60, 75, 90]
        default_dur = p['duration'] if p['duration'] in duration_options else 60
        duration = st.pills(
            "Session Duration (minutes)",
            options=duration_options,
            default=default_dur,
            format_func=lambda m: f"{m} min",
            selection_mode="single",
        ) or default_dur

        st.info(f"⏱️ **Recommended session length:** {m_lo}–{m_hi} minutes ({days} days/week).")
        if rec_group(goal) == "weight_loss":
            lv = level.lower()
            r_lo, r_hi = WL_RESISTANCE_MIN[lv]
            c_lo, c_hi = WL_CARDIO_MIN[lv]
            st.caption(f"Weight loss combines {r_lo}–{r_hi} min of resistance work + {c_lo}–{c_hi} min of cardio "
                       "(plus warm-up & cooldown).")

    if st.button("Generate My Plan ⚡", type="primary", use_container_width=True):
        st.session_state.profile.update({
            "age": age, "level": level, "goal": goal, "location": location,
            "equipment": equipment, "days": days, "duration": duration,
            "limited_dumbbell_weight": limited_db, "max_dumbbell_kg": max_db_kg,
        })
        navigate_to('loading')
        full_rerun()


def page_loading():
    st.title("Building Your Plan...")
    steps = [
        "Checking your fitness level and progression state...",
        "Applying safety rules (equipment, age & joint-pain filters)...",
        "Scoring and ranking exercises for your goal...",
        "Assembling balanced sessions with warm-ups & cooldowns...",
    ]

    with st.status("Running recommendation engine...", expanded=True) as status:
        progress_bar = st.progress(0)
        for i, step in enumerate(steps):
            st.write(f"✓ {step}")
            progress_bar.progress((i + 1) * 25)
            time.sleep(0.45)
        st.session_state.weekly_plan = generate_plan()
        status.update(label="Workout plan ready!", state="complete", expanded=False)

    time.sleep(0.35)
    navigate_to(next_page_after_plan_creation())
    full_rerun()


@st.fragment
def render_day_fragment(day, day_data, session_minutes):
    """Isolated interactive card for one workout day so editing weights or actual reps
    updates smoothly without reloading or scrolling the whole page."""
    rated = day in st.session_state.week_feedback
    total_minutes = day_data["Seconds"].sum() / 60

    with st.container(border=True):
        st.subheader(f"{day} · {day_data['Focus'].iloc[0]}")
        st.caption(f"⏱️ Estimated time: ~{total_minutes:.0f} min (target {session_minutes} min)"
                   + ("  |  ✅ **Feedback Submitted**" if rated else ""))

        if total_minutes < 0.8 * session_minutes:
            st.caption(f"⚠️ Shorter than {session_minutes} min because fewer "
                       f"{day_data['Focus'].iloc[0].split(' + ')[0]} exercises match your current equipment/location.")

        ordered = day_data.assign(_s=day_data["Section"].map(SECTION_ORDER.index)).sort_values("_s", kind="stable")
        rows = list(ordered.iterrows())
        w_drafts = st.session_state.weight_drafts.setdefault(day, {})
        r_drafts = st.session_state.rep_drafts.setdefault(day, {})
        # Initialise even collapsed cards, preserving explicit cleared values.
        for _, row in rows:
            if row["Section"] != "Main":
                continue
            name = row["Exercise"]
            target = parse_prescribed_reps(row["Reps"])
            if target is not None:
                sets = int(row["Sets"])
                r_drafts[name] = normalise_set_reps(r_drafts.get(name, target), sets, target)
                if rated:
                    saved = next((e.get("set_reps", {}).get(name) for e in st.session_state.session_log
                                  if e.get("week") == st.session_state.week_number and e.get("day") == day), None)
                    if saved is not None:
                        r_drafts[name] = normalise_set_reps(saved, sets, target)
            if is_weighted(row["Equipment"]):
                w_drafts.setdefault(name, st.session_state.weights.get(name))

        signature = (st.session_state.get("user_id"), st.session_state.week_number,
                     day, tuple(str(row["Exercise"]) for _, row in rows))
        if st.session_state.get("_card_signature") != signature:
            st.session_state["_card_signature"] = signature
            st.session_state["_card_open"] = 0
            st.session_state["_card_done"] = []
            st.session_state["_card_generation"] = st.session_state.get("_card_generation", 0) + 1
        prefix = f"exercise_card_{st.session_state['_card_generation']}"
        done = st.session_state["_card_done"]
        st.caption(f"{len(done)} of {len(rows)} exercises marked complete")
        st.progress(len(done) / max(1, len(rows)))

        def toggle_card(index):
            st.session_state["_card_open"] = None if st.session_state["_card_open"] == index else index

        def complete_card(index):
            if index not in done:
                done.append(index)
            st.session_state["_card_open"] = next(
                (j for j in range(index + 1, len(rows)) if j not in done),
                next((j for j in range(len(rows)) if j not in done), None))

        def number_control(label, key, drafts, name, step, minimum, maximum, fmt):
            # Streamlit's numeric input provides native +/- controls and direct entry.
            # Drafts survive widget cleanup when a card is collapsed or a page changes.
            if key not in st.session_state:
                value = drafts.get(name)
                st.session_state[key] = None if value is None else (int(value) if isinstance(step, int) else float(value))
            def changed():
                drafts[name] = st.session_state[key]
            value = st.number_input(label, min_value=minimum, max_value=maximum,
                                    step=step, format=fmt, value=None, key=key,
                                    on_change=changed, disabled=rated,
                                    placeholder="Enter value")
            if not rated:
                drafts[name] = value

        for i, (_, row) in enumerate(rows):
            name = row["Exercise"]
            main = row["Section"] == "Main"
            target = parse_prescribed_reps(row["Reps"]) if main else None
            weighted = main and is_weighted(row["Equipment"])
            with st.container(border=True, key=f"exercise_panel_{prefix}_{i}"):
                opened = st.session_state["_card_open"] == i
                mark = "✓" if i in done else "○"
                arrow = "▴" if opened else "▾"
                st.button(f"{mark} {name}  {arrow}", key=f"{prefix}_open_{i}",
                          use_container_width=True, on_click=toggle_card, args=(i,))
                st.caption(f"{row['Section']} · {row['Sets']} sets · {row['Reps']} · Rest {row['Rest']}")
                if opened:
                    st.caption(f"{row['Target']} · {row['Equipment']}")
                    show_workout_card_photos(name)
                    if target is not None:
                        st.markdown("**Set ~ Reps**")
                        with st.container(key=f"compact_reps_{prefix}_{i}"):
                            rep_columns = st.columns(int(row["Sets"]), gap="small")
                            for set_index, rep_column in enumerate(rep_columns):
                                set_key = f"{prefix}_reps_{i}_{set_index}"
                                if set_key not in st.session_state:
                                    st.session_state[set_key] = r_drafts[name][set_index]
                                def save_set(key=set_key, exercise=name, index=set_index):
                                    r_drafts[exercise][index] = st.session_state[key]
                                with rep_column:
                                    value = st.number_input(f"Set {set_index + 1} reps", min_value=0,
                                                            max_value=99, step=1, format="%d", value=None,
                                                            key=set_key, on_change=save_set, disabled=rated,
                                                            label_visibility="collapsed", placeholder="—")
                                if not rated:
                                    r_drafts[name][set_index] = value
                    if weighted:
                        units = st.session_state.weight_units
                        unit = st.radio("Weight unit", ["kg", "lbs"], horizontal=True,
                                        index=1 if units.get(name) == "lbs" else 0,
                                        key=f"{prefix}_unit_{i}", disabled=rated)
                        units[name] = unit
                        factor = 0.45359237 if unit == "lbs" else 1.0
                        previous = st.session_state.weights.get(name)
                        if previous is not None:
                            st.caption(f"Last logged weight: {previous / factor:.2f} {unit}")
                        key = f"{prefix}_weight_{i}_{unit}"
                        # Refresh display on unit changes; canonical drafts remain in kg.
                        marker = f"{prefix}_last_unit_{i}"
                        if key not in st.session_state or st.session_state.get(marker) != unit:
                            kg = w_drafts.get(name)
                            st.session_state[key] = None if kg is None else round(kg / factor, 2)
                        st.session_state[marker] = unit
                        def save_load(k=key, exercise=name, scale=factor):
                            value = st.session_state[k]
                            w_drafts[exercise] = None if value is None else value * scale
                        st.number_input(f"Weight ({unit})", min_value=0.01,
                                        max_value=2205.0 if unit == "lbs" else 999.99,
                                        step=0.5, format="%.2f", value=None, key=key,
                                        on_change=save_load, disabled=rated, placeholder="Enter value")
                    if target is not None or weighted:
                        st.caption("Type your reps or weight. Clear a field to skip logging it.")
                    if st.button("View Exercise Guide", key=f"{prefix}_guide_{i}", use_container_width=True):
                        st.session_state.selected_exercise = row
                        navigate_to('exercise_detail')
                        full_rerun()
                    st.button("Complete Exercise" if i not in done else "Next Exercise",
                              key=f"{prefix}_done_{i}", type="primary", use_container_width=True,
                              disabled=rated, on_click=complete_card, args=(i,))
        if len(done) == len(rows):
            st.success("All exercises marked complete. Submit your workout feedback below.")
        st.caption("Your reps and weights are saved when you submit feedback. You can reopen any exercise to edit them before submitting.")
        if st.button("Completed" if rated else "Complete & Rate Workout", key=f"{prefix}_feedback",
                     disabled=rated, type="primary", use_container_width=True):
            st.session_state.feedback_day = day
            navigate_to('feedback')
            full_rerun()


def page_plan():
    if st.button("⌂ Back to Home"):
        navigate_to('home')
        full_rerun()

    st.title("Your Personalized Plan")
    p = st.session_state.profile
    prog = st.session_state.progression
    st.caption(f"**Week {st.session_state.week_number}** · **{p.get('goal')}** · **{p.get('level')}** · **{p.get('days')} Days/Week**")
    show_flash()

    if p.get("limited_dumbbell_weight"):
        st.info(
            f"🏋️ **Fixed-dumbbell mode is on (max {float(p.get('max_dumbbell_kg', 10.0)):g} kg).** "
            "Log your weight and actual reps. At your heaviest weight, the app can add reps after the week ends, "
            "then introduce slower reps and, if available, harder one-arm or one-leg exercises."
        )
    elif prog["weight_up_week"] == st.session_state.week_number:
        st.success("🏋️ **Time to level up your weight!** You hit the top of your rep range last week. "
                   "Choose a manageable available load increase and restart from the lower rep target.")

    with st.expander("💡 How to pick weights & progress"):
        st.write(
            "Choose a weight you can lift with clean form where the last 2 reps feel challenging. "
            "Sets stay fixed each week: you progress by adding reps first, then increasing weight (or tempo & unilateral variations if your dumbbell weight is limited). "
            "Reps and weights entered in the exercise cards apply once you submit that day's feedback."
        )

    plan_df = st.session_state.weekly_plan
    for note in plan_df.attrs.get("planning_notes", []):
        st.warning(note)
    if plan_df.empty:
        st.error("No exercises matched your criteria. Please adjust your equipment, location, or fitness level.")
        return

    session_minutes = int(p.get("duration", 60))
    days_list = ordered_workout_days(plan_df)
    if len(days_list) < int(p.get("days", len(days_list))):
        st.warning("Fewer training days could be generated than requested. No excluded exercise was reintroduced. Review your equipment or schedule.")
    n_rated = sum(day in st.session_state.week_feedback for day in days_list)
    n_days = len(days_list)
    current_day = next_workout_day(plan_df, st.session_state.week_feedback)

    # Visual Weekly Completion Bar
    with st.container(border=True):
        st.write(f"**Weekly Progress:** {n_rated} of {n_days} workouts completed")
        st.progress(n_rated / max(n_days, 1))
        skipped = st.session_state.skipped_days
        if skipped:
            st.caption(f"{len(skipped)} workout(s) skipped this week.")
        if current_day is not None:
            with st.expander("Skip workout or week"):
                st.caption("Skipped workouts are not counted as completed or rated. Completed sessions still guide progression.")
                if st.button(f"Skip {current_day} workout", use_container_width=True):
                    skipped.append(current_day)
                    st.session_state.skip_log.append({"week": st.session_state.week_number, "day": current_day})
                    st.session_state.weight_drafts.pop(current_day, None)
                    st.session_state.rep_drafts.pop(current_day, None)
                    st.session_state.flash = ("info", f"{current_day} workout skipped.")
                    full_rerun()
                confirm = st.checkbox("Confirm skipping all remaining workouts this week", key=f"skip_confirm_{st.session_state.week_number}")
                if st.button("Skip remaining week", disabled=not confirm, use_container_width=True):
                    week = st.session_state.week_number
                    for day in days_list:
                        if day not in st.session_state.week_feedback and day not in skipped:
                            st.session_state.skip_log.append({"week": week, "day": day})
                    messages = finish_week()
                    st.session_state.flash = ("success", f"Week {week} ended. " + " ".join(messages))
                    navigate_to('plan')
                    full_rerun()

    # Show only the first unfinished scheduled workout.
    if current_day is None:
        st.success("All scheduled workouts are completed or skipped.")
        if st.button("Start Next Week", type="primary", use_container_width=True):
            week = st.session_state.week_number
            messages = finish_week()
            st.session_state.flash = ("success", f"Week {week} complete. " + " ".join(messages))
            navigate_to('plan')
            full_rerun()
        return

    st.caption(f"Workout {days_list.index(current_day) + 1} of {n_days} · Week {st.session_state.week_number}")
    render_day_fragment(current_day, plan_df[plan_df['Day'] == current_day], session_minutes)

    with st.expander("Weekly schedule"):
        for day in days_list:
            status = ("Completed" if day in st.session_state.week_feedback
                      else "Skipped" if day in st.session_state.skipped_days
                      else "Next workout" if day == current_day else "Upcoming")
            focus = plan_df.loc[plan_df["Day"] == day, "Focus"].iloc[0]
            st.write(f"**{day}:** {focus} — {status}")


PHOTO_FRAME_CSS = """
<style>
.ex-photos {
    display: grid; grid-template-columns: 1fr 1fr; gap: 12px;
    padding: 12px; margin: 8px 0 6px 0;
    background: linear-gradient(180deg, #ECFDF5, #F8FAFC);
    border: 1.5px solid #6EE7B7; border-radius: 16px;
    box-shadow: 0 4px 14px rgba(5, 150, 105, 0.08);
}
.ex-photos figure { margin: 0; display: flex; flex-direction: column; gap: 6px; }
.ex-photos .ex-photo {
    background: #FFFFFF; border-radius: 12px; overflow: hidden;
    border: 1px solid #CBD5E1; aspect-ratio: 3 / 2;
    display: flex; align-items: center; justify-content: center;
}
.ex-photos img { width: 100%; height: 100%; object-fit: cover; display: block; }
.ex-photos figcaption {
    text-align: center; font-size: 0.9rem; font-weight: 700; letter-spacing: 0.03em;
    color: #065F46; text-transform: uppercase;
}
.ex-photos figcaption span { color: #059669; font-weight: 800; margin-right: 5px; }
@media (max-width: 520px) {
    .ex-photos { grid-template-columns: 1fr; gap: 10px; padding: 10px; }
    .ex-photos figcaption { font-size: 0.88rem; }
}
</style>
"""


def show_exercise_photos(image_1, image_2):
    """Two photos side by side on desktop, stacked cleanly on narrow phones."""
    st.markdown(PHOTO_FRAME_CSS + f"""
<div class="ex-photos">
  <figure><div class="ex-photo"><img src="{escape(image_1)}" alt="Start position" loading="lazy"></div>
          <figcaption><span>1.</span>Start Position</figcaption></figure>
  <figure><div class="ex-photo"><img src="{escape(image_2)}" alt="End position" loading="lazy"></div>
          <figcaption><span>2.</span>End Position</figcaption></figure>
</div>""", unsafe_allow_html=True)


def show_workout_card_photos(exercise_name):
    """Compact database photo pair, displayed only in the open workout card."""
    key = str(exercise_name).strip().lower()
    match = exercise_kb[exercise_kb["exercise_name"].astype(str).str.strip().str.lower() == key]
    if match.empty:
        return
    entry = match.iloc[0]
    photos = []
    for column, label in (("image_1", "Start position"), ("image_2", "End position")):
        value = entry.get(column, "")
        if pd.notna(value) and str(value).strip():
            url = escape(str(value).strip(), quote=True)
            photos.append(f'<figure style="width:100%;max-width:200px;margin:0;text-align:center;">'
                          f'<img src="{url}" alt="{label}" loading="lazy" '
                          'style="display:block;width:100%;max-width:200px;height:150px;object-fit:contain;background:white;border-radius:8px;border:1px solid #CBD5E1;box-sizing:border-box;">'
                          f'<figcaption style="font-size:0.75rem;font-weight:600;margin-top:4px;">{label}</figcaption></figure>')
    if photos:
        st.markdown('<div style="display:flex;flex-direction:column;align-items:center;gap:12px;width:100%;margin:8px 0 12px;">'
                    + ''.join(photos) + '</div>', unsafe_allow_html=True)


def page_exercise_detail():
    ex = st.session_state.selected_exercise
    if st.button("⬅ Back to Plan"):
        navigate_to('plan')
        full_rerun()

    st.title(ex["Exercise"])

    with st.container(border=True):
        col1, col2 = st.columns(2)
        col1.metric("Target Muscle", ex["Target"])
        col1.metric("Equipment", ex["Equipment"])
        col1.metric("Type", ex["Type"])
        col2.metric("Difficulty", ex["Difficulty"])
        col2.metric("Prescription", f"{ex['Sets']} Sets × {ex['Reps']}")
        col2.metric("Rest", ex.get("Rest", "Not specified"))

    key = str(ex["Exercise"]).strip().lower()
    match = exercise_kb[exercise_kb["exercise_name"].astype(str).str.strip().str.lower() == key]
    kb_row = match.iloc[0] if not match.empty else None
    if kb_row is not None and kb_row["image_1"] and kb_row["image_2"]:
        show_exercise_photos(kb_row["image_1"], kb_row["image_2"])
        source_name = str(kb_row.get("photo_source", "") or "")
        credit = "Photos: Free Exercise DB (public domain)"
        if source_name and source_name.lower() != key:
            credit += f", entry “{source_name}”"
        st.caption(credit + ".")
    else:
        st.info("Photos are not available for this exercise.")

    with st.container(border=True):
        st.subheader("How to perform this exercise")
        st.write(ex["Instructions"])

    with st.container(border=True):
        st.subheader("Why we recommended this")
        reasons = f"""
        ✓ Matches your **{st.session_state.profile.get('goal')}** goal  
        ✓ Available at your selected location (**{st.session_state.profile.get('location')}**)  
        ✓ Within your currently permitted difficulty tier  
        ✓ Uses equipment you have (**{ex['Equipment']}**)
        """
        if ex["Type"] == "Compound":
            reasons += "\n        ✓ Compound lift, placed early in your session while you are fresh"
        if ex["Movement"] == "Unilateral":
            reasons += "\n        ✓ One-sided movement, helping balance left-to-right strength"
        if kb_row is not None and str(kb_row.get("rating", "")).strip() not in ("", "nan"):
            reasons += f"\n        ✓ Highly rated by users ({float(kb_row['rating']):.1f} / 10 on megaGym)"
        st.success(reasons)
        if "Similarity" in ex and pd.notna(ex["Similarity"]):
            st.caption(f"Profile match: {float(ex['Similarity'])*100:.1f}% — how closely it matches your profile, not how safe it is.")
        if "Score" in ex and str(ex["Score"]) not in ("", "nan"):
            st.caption(f"Ranking score: {float(ex['Score']):.2f} — helps the app choose which exercises to recommend. Higher scores rank higher.")


def page_feedback():
    if st.button("⬅ Back to Plan"):
        navigate_to('plan')
        full_rerun()

    day = st.session_state.feedback_day
    plan_df = st.session_state.weekly_plan
    if day is None or plan_df.empty or day not in plan_df["Day"].values:
        st.info("Pick a workout day on the plan page to leave feedback.")
        return

    st.title("Workout Complete! 🎉")
    st.write(f"Log your session for **{day}** to adapt your upcoming workouts.")

    with st.container(border=True):
        diff_options = ["Too Easy", "Perfect", "Moderate", "Too Hard"]
        difficulty = st.pills(
            "How difficult was today's workout?",
            options=diff_options,
            default=None,
            selection_mode="single",
            key=f"feedback_difficulty_{st.session_state.week_number}_{day}",
        )
        difficulty_help = {
            "Too Easy": "Ready to add up to 2 reps per set next week.",
            "Perfect": "Ready to add up to 1 rep per set next week.",
            "Moderate": "Keep my reps the same next week.",
            "Too Hard": "Make next week's workout easier.",
        }
        if difficulty in diff_options:
            st.caption(difficulty_help[difficulty] + " Your full week's feedback decides the change.")
        else:
            st.caption("Optional: if you skip this, Moderate will be recorded.")

        rating = st.slider("Overall Session Rating (1 = Poor, 5 = Excellent)", 1, 5, 4,
                           help="This rates your experience. It does not change your reps or weights.")

    # The workout cards are the only place where reps and weights are entered.
    main_today = plan_df[(plan_df["Day"] == day) & (plan_df["Section"] == "Main")].reset_index(drop=True)

    exercises_today = list(dict.fromkeys(plan_df[plan_df["Day"] == day]["Exercise"]))
    with st.container(border=True):
        st.subheader("Exercise-Specific Flags (Optional)")
        too_heavy = st.multiselect(f"🏋️ {TAG_TOO_HEAVY} (excluded from future plans)", exercises_today)
        exhausting = st.multiselect(f"😮‍💨 {TAG_EXHAUSTING} (adds rest / shortens cardio)", exercises_today)
        joint_pain = st.multiselect(f"🩹 {TAG_JOINT_PAIN} (excluded from future plans; alternatives when available)", exercises_today)
        notes = st.text_area("Session Notes (optional)", placeholder="How did your energy or form feel today?")

    if st.button("Submit Feedback ✅", type="primary", use_container_width=True):
        # Treat skipped difficulty feedback as Moderate.
        if difficulty not in diff_options:
            difficulty = "Moderate"
        week = st.session_state.week_number
        first_time = day not in st.session_state.week_feedback
        st.session_state.week_feedback[day] = difficulty
        notes_out = []

        if first_time:
            for name in too_heavy:
                record_tag(name, TAG_TOO_HEAVY)
            for name in exhausting:
                record_tag(name, TAG_EXHAUSTING)
            st.session_state.completed_workouts += 1
        st.session_state.session_log = [
            e for e in st.session_state.session_log if not (e["week"] == week and e["day"] == day)
        ] + [{"week": week, "day": day, "difficulty": difficulty, "rating": rating, "notes": notes}]
        if st.session_state.get("user_id"):
            try:
                db_log_feedback(st.session_state.user_id, st.session_state.nickname, st.session_state.session_log[-1])
            except Exception:
                pass

        typed_w = st.session_state.weight_drafts.pop(day, {})
        typed_reps = st.session_state.rep_drafts.pop(day, {})
        profile = st.session_state.profile
        prog = st.session_state.progression
        limited_db = bool(profile.get("limited_dumbbell_weight", False))
        max_db_kg = float(profile.get("max_dumbbell_kg", 10.0))

        for _, m_row in main_today.iterrows():
            name = m_row["Exercise"]
            equipment = m_row["Equipment"]
            kg = typed_w.get(name, st.session_state.weights.get(name))
            if kg and is_weighted(equipment):
                save_weight(name, kg)

            rec_reps = parse_prescribed_reps(m_row["Reps"])
            set_values = normalise_set_reps(typed_reps.get(name, rec_reps), int(m_row["Sets"]), rec_reps)
            if rec_reps is not None:
                st.session_state.session_log[-1].setdefault("set_reps", {})[name] = set_values
            done_reps = progression_reps(set_values)
            if rec_reps is not None and done_reps is not None:
                st.session_state.actual_reps[name] = int(done_reps)
                # A fixed-dumbbell review uses this session's displayed, logged load.
                at_weight_cap = kg is not None and float(kg) >= max_db_kg - 0.01
                is_db = is_dumbbell_equipment(equipment)
                if first_time and is_db and limited_db and at_weight_cap:
                    ex_msg = update_fixed_dumbbell_exercise(
                        prog=prog,
                        exercise_name=name,
                        recommended_reps=rec_reps,
                        actual_reps=int(done_reps),
                        day_difficulty=difficulty,
                        profile=profile,
                    )
                    prog["history"].append(f"Week {week} ({day}): {ex_msg}")
                    notes_out.append(ex_msg)

        for name in joint_pain:
            n_similar = blacklist_exercise(name)
            notes_out.append(f"{name} was blacklisted" + (f" along with {n_similar} similar exercise(s)." if n_similar else "."))
        if joint_pain:
            new_plan, messages = purge_blacklisted(plan_df, set(st.session_state.week_feedback) | set(st.session_state.skipped_days))
            st.session_state.weekly_plan = new_plan
            notes_out.extend(messages)

        remaining_plan = st.session_state.weekly_plan
        if next_workout_day(remaining_plan, st.session_state.week_feedback) is None:
            messages = finish_week()
            notes_out.append(f"Week {week} complete. " + " ".join(messages) + f" Week {week + 1}'s plan is ready.")

        st.session_state.flash = ("success", "Feedback saved! " + " ".join(notes_out))
        navigate_to('progress')
        full_rerun()


def page_progress():
    if st.button("⬅ Back to Home"):
        navigate_to('home')
        full_rerun()

    st.title("My Progress")
    show_flash()
    upcoming = next_workout_day(st.session_state.weekly_plan, st.session_state.week_feedback)
    if upcoming and st.button(f"View Next Workout · {upcoming}", type="primary", use_container_width=True):
        navigate_to('plan')
        full_rerun()

    with st.container(border=True):
        col1, col2 = st.columns(2)
        col1.metric("Workouts Completed", st.session_state.completed_workouts)
        col2.metric("Current Week", st.session_state.week_number)

    prog = st.session_state.progression
    profile = st.session_state.profile
    level_rank = LEVEL_RANK.get(str(profile.get("level", "Beginner")).lower(), 1)
    user_goal = goal_key(str(profile.get("goal", "General Fitness")).lower().replace(" ", "_"))
    sets, _, _, _ = base_prescription(user_goal, level_rank)
    low, top_weighted, top_bodyweight = rep_limits(user_goal, level_rank)
    reps_now = min(low + prog["reps_bump"], top_weighted)
    bodyweight_now = min(low + prog["bodyweight_reps"], top_bodyweight)
    fixed_mode = bool(profile.get("limited_dumbbell_weight"))
    max_dumbbell = float(profile.get("max_dumbbell_kg", 10.0))
    mode_text = (
        f"On — max {max_dumbbell:g} kg" if fixed_mode
        else "Off — enable in your profile if needed"
    )
    allowed_rank = min(3, level_rank + prog["difficulty_bump"])
    allowed_level = {1: "Beginner", 2: "Intermediate", 3: "Advanced"}[allowed_rank]
    if level_rank >= 3:
        harder_text = "Already at the highest level"
    elif prog["difficulty_bump"]:
        harder_text = f"Unlocked — up to {allowed_level}"
    else:
        harder_text = f"Not yet unlocked — up to {allowed_level}"

    with st.expander("Workout Progression", expanded=False):
        st.caption("Your targets change based on your weekly feedback.")
        st.markdown(f"""
- **Usual sets:** {sets} per exercise
- **Weighted exercises:** {reps_now} reps per set (goal: {low}–{top_weighted})
- **Bodyweight exercises:** {bodyweight_now} reps per set (goal: {low}–{top_bodyweight})
- **Fixed-dumbbell mode:** {mode_text}
- **Rep cycles completed:** {prog['weight_stage']}
- **Harder exercises:** {harder_text}
        """)
        st.caption(
            "A completed rep cycle means you finished a standard rep range, "
            "not that you lifted a heavier weight. Your session may use fewer reps or sets to fit your time."
        )

        ex_states = prog.get("exercise_states") or {}
        if fixed_mode and ex_states:
            st.markdown("**Your fixed-dumbbell targets**")
            stage_labels = {1: "Add reps", 2: "Move slowly", 3: "One side at a time"}
            state_rows = [
                {
                    "Exercise": name,
                    "Stage": stage_labels.get(st_d.get("tier", 1), "Add reps"),
                    "Rep goal per set": st_d.get("target_reps", low),
                    "Rep speed": "Slow" if st_d.get("tempo_active") else "Normal",
                }
                for name, st_d in ex_states.items()
            ]
            st.dataframe(pd.DataFrame(state_rows), hide_index=True, use_container_width=True)
            st.caption("Check your workout plan for this session's actual targets.")
        elif fixed_mode:
            st.caption("Log your heaviest available dumbbell weight and completed reps to start tracking these targets.")

        if st.checkbox("Show how your workout gets harder", key="show_progression_guide"):
            st.markdown(f"""
**1. When you can use heavier weights**

- **Perfect:** Add up to {PERFECT_REP_STEP} rep per set next week when all rated sessions were Perfect.
- **Too Easy:** Add up to {EASY_REP_STEP} reps per set, unless a session was Moderate or Too Hard.
- **Moderate:** Keep reps the same, even if other workouts felt easy.
- **Too Hard:** Reduce reps or make the workout easier. This takes priority over all other ratings.
- Once you reach {top_weighted} reps, a positive weekly update can suggest a heavier weight and restart at {low} reps.
- No ratings? Your targets stay the same.

**2. When your dumbbells cannot get heavier**

Turn on fixed-dumbbell mode in your profile. Log your weight and completed reps.

1. **Add reps:** At your heaviest available weight, your target can rise by 1–2 reps per week, up to {FIXED_DB_COMPOUND_CEILING} for exercises using several muscle groups or {FIXED_DB_ISOLATION_CEILING} for isolation exercises.
2. **Move slowly:** Confirm that rep limit in {FIXED_DB_CEILING_CONFIRM} weekly reviews. Start again at lower reps, taking 3 seconds to lower, 1 second to pause and 1 second to lift.
3. **Train one side at a time:** Reach the limit again for {FIXED_DB_CEILING_CONFIRM} rated weeks with slow reps. The app looks for a suitable harder single-arm or single-leg exercise. If none is available, keep your current exercise.

Moderate keeps your rep goal and speed the same. If a workout is too hard or you cannot complete enough reps, the app can reduce the target or remove slow reps. You do not need to buy heavier dumbbells.
            """)

    with st.expander("Strength & Weight Tracker", expanded=False):
        w_log = pd.DataFrame(st.session_state.weight_log)
        if w_log.empty:
            st.write("Enter weights in the **Weight (kg)** column of your workout plan to track strength gains here.")
        else:
            w_log = w_log.sort_values("week")
            summary = w_log.groupby("exercise").agg(
                first_week=("week", "first"), start=("kg", "first"),
                now=("kg", "last"), best=("kg", "max")
            ).reset_index()
            summary["change"] = summary["now"] - summary["start"]
            improved = int((summary["change"] > 0).sum())

            c1, c2, c3 = st.columns(3)
            c1.metric("Tracked Lifts", len(summary))
            c2.metric("Progressed", improved)
            c3.metric("Total Added", f"+{summary['change'].clip(lower=0).sum():.1f} kg")

            st.dataframe(
                summary.rename(columns={"exercise": "Exercise", "first_week": "Start Wk", "start": "Start (kg)",
                                        "now": "Current (kg)", "best": "Best (kg)", "change": "Change (kg)"}),
                hide_index=True, use_container_width=True,
                column_config={c: st.column_config.NumberColumn(format="%.1f")
                               for c in ["Start (kg)", "Current (kg)", "Best (kg)", "Change (kg)"]}
            )

            choice = st.selectbox("Select exercise trend:", sorted(summary["exercise"]))
            ex_hist = w_log[w_log["exercise"] == choice].sort_values("week")
            if len(ex_hist) > 1:
                if HAS_PLOTLY:
                    fig = px.line(
                        ex_hist, x="week", y="kg", markers=True,
                        title=f"{choice} Progression (kg)",
                        labels={"week": "Week", "kg": "Load (kg)"},
                    )
                    fig.update_traces(line_color="#059669", marker_size=9)
                    fig.update_layout(
                        plot_bgcolor="#FFFFFF",
                        paper_bgcolor="#FFFFFF",
                        font=dict(size=15, color="#0F172A"),
                        xaxis=dict(dtick=1),
                        margin=dict(l=10, r=10, t=40, b=10),
                    )
                    st.plotly_chart(fig, use_container_width=True)
                else:
                    st.line_chart(ex_hist.set_index("week")["kg"], y_label="kg", x_label="Week")
            else:
                st.caption(f"{choice}: {ex_hist['kg'].iloc[0]:.1f} kg in Week {ex_hist['week'].iloc[0]}. "
                           "Log weights across 2+ weeks to view the trend chart.")

    with st.container(border=True):
        st.subheader("Weekly Progress History")
        if prog["history"]:
            for entry in reversed(prog["history"]):
                st.markdown(f"* {friendly_adaptation_entry(entry)}")
        else:
            st.write("Complete a week of workouts to see how your plan adapts.")

    if st.session_state.blacklisted_exercises:
        with st.container(border=True):
            st.subheader("Excluded for Joint Pain")
            st.write(", ".join(sorted(x.title() for x in st.session_state.blacklisted_exercises)))


def page_learn():
    if st.button("⌂ Back to Home"):
        navigate_to('home')
        full_rerun()

    st.title("Training Guide")
    st.write("Quick explanations of training terms and evidence-based tips for safe progress.")

    glossary = [
        ("Workout Basics", "Sets", "A set is a group of repetitions performed before resting.", "3 sets of 10 means you perform 10 repetitions, rest, and repeat twice."),
        ("Workout Basics", "Reps", "Repetitions are the number of times you complete a movement in one set.", "8–12 reps means aim for at least 8 controlled repetitions and no more than 12."),
        ("Workout Basics", "Rest", "Rest is the recovery time between sets so you can maintain technique and effort.", "Heavy strength sets usually need more rest than lighter accessory exercises."),
        ("Movement Terms", "Compound Exercise", "A compound exercise uses more than one joint and trains several muscle groups together.", "A squat trains the legs and glutes while your core stabilizes your body."),
        ("Movement Terms", "Isolation Exercise", "An isolation exercise focuses more directly on one muscle group or joint action.", "A bicep curl mainly trains elbow flexion and the biceps."),
        ("Movement Terms", "Unilateral", "A unilateral exercise works one side of the body at a time.", "A reverse lunge or single-arm dumbbell row can help reveal left-to-right differences."),
        ("Movement Terms", "Bilateral", "A bilateral exercise uses both sides of the body together.", "A barbell squat, bench press, or standard push-up is bilateral."),
        ("Plan Structure", "Warm-up", "A warm-up raises body temperature and prepares the joints and muscles for the main workout.", "Use light movement and rehearsal sets before demanding lifts."),
        ("Plan Structure", "Finisher", "A finisher is a short final block, often cardio or flexibility work, completed after resistance training.", "Brisk walking or a chest stretch can appear at the end of a session."),
        ("Progression", "Progressive Overload", "Progressive overload is a gradual increase in training challenge as your body adapts.", "Your feedback can increase, reduce or maintain your rep target. After completing a rep range, the app may suggest a heavier weight and restart at lower reps."),
        ("Progression", "Fixed-Dumbbell Progression", "When fixed-dumbbell mode is on, you can add reps, then move more slowly and try a harder one-side-at-a-time exercise if available.", "At your heaviest weight, log your weight and completed reps. Weekly feedback determines your next target."),
        ("Progression", "Tempo (3-1-1-0)", "Tempo controls repetition speed: 3 seconds lowering the weight, 1 second pause at the bottom stretch, 1 second lifting, and 0 seconds pause at the top.", "Slowing down the lowering phase increases muscle tension without needing heavier dumbbells."),
        ("Progression", "Choosing Your Weight", "Pick a weight you can lift comfortably for every repetition with good form. The last two repetitions should feel hard but still controlled.", "If you cannot finish the reps, go lighter. If all reps feel very easy, rate the workout Too Easy. Type the weight you use in the Weight (kg) column of your plan."),
        ("Progression", "Recovery", "Recovery is the time your body needs to repair and adapt between training sessions.", "Sleep, nutrition, rest days, and manageable training volume all support recovery."),
    ]

    workout_tips = [
        ("Build consistency before complexity", "The most productive program is one you can repeat week after week. Start with a schedule that fits your life, learn the core movements, and avoid changing exercises or methods every session.", "ACSM resistance-training guidelines", "https://acsm.org/resistance-training-guidelines-update-2026/"),
        ("Train every major muscle group", "A balanced program should include the legs, hips, back, chest, abdomen, shoulders, and arms. Covering these areas supports general strength and reduces muscular imbalances.", "U.S. Physical Activity Guidelines", "https://www.health.gov/PAguidelines/pdf/paguide.pdf"),
        ("Strength train at least twice each week", "For general health, muscle-strengthening work for all major muscle groups should be included on at least two days each week.", "U.S. Physical Activity Guidelines", "https://www.health.gov/PAguidelines/pdf/paguide.pdf"),
        ("Progress gradually", "Increase only one or two training demands at a time: for example, one extra repetition or a small amount of weight. This app keeps sets fixed and raises reps first, then weight.", "U.S. Physical Activity Guidelines", "https://www.health.gov/PAguidelines/pdf/paguide.pdf"),
        ("Match training to the goal", "Strength development benefits from heavier loading and lower repetition ranges, while muscle growth is supported by sufficient weekly training volume.", "ACSM resistance-training guidelines", "https://acsm.org/resistance-training-guidelines-update-2026/"),
        ("Accumulate useful weekly volume", "Muscle growth is influenced by the amount of challenging work a muscle receives over the week, not by one exhausting workout alone.", "ACSM resistance-training guidelines", "https://acsm.org/resistance-training-guidelines-update-2026/"),
        ("Use controlled repetitions", "Do not rush the lowering phase or let momentum replace muscular control. Controlled repetitions protect joints and improve muscle engagement.", "ACSM injury-prevention guidance", "https://www.acsm.org/docs/default-source/files-for-resource-library/smb-resistance-training-and-injury-prevention.pdf"),
        ("Warm up for the session you are about to do", "Use a short period of easy movement and lighter rehearsal sets before demanding lifts to prepare your joints and check how your body feels.", "CDC guidance on exercise pain", "https://archive.cdc.gov/www_cdc_gov/arthritis/basics/physical-activity/pain.html"),
        ("Treat joint pain differently from normal effort", "Muscular effort is expected, but sharp joint pain or swelling is a signal to stop and flag the exercise so the app replaces it with a safer alternative.", "CDC joint-friendly activity guidance", "https://www.cdc.gov/arthritis/prevention/"),
        ("Use a pain-free resistance level", "Choose a weight, band, or bodyweight variation that allows stable, controlled repetitions without joint discomfort.", "CDC joint-friendly activity guidance", "https://www.cdc.gov/arthritis/prevention/"),
        ("Keep cardio and flexibility as finishers", "Performing technical resistance exercises while fresh preserves energy and form before cardio or stretching finishers.", "ACSM resistance-training guidelines", "https://acsm.org/resistance-training-guidelines-update-2026/"),
        ("Use compound movements as the foundation", "Squats, presses, rows, hinges, and lunges train several joints and muscle groups efficiently.", "ACSM resistance-training guidelines", "https://acsm.org/resistance-training-guidelines-update-2026/"),
        ("Include both sides of the body", "Unilateral exercises help identify and balance left-to-right differences in strength and stability.", "ACSM injury-prevention guidance", "https://www.acsm.org/docs/default-source/files-for-resource-library/smb-resistance-training-and-injury-prevention.pdf"),
        ("Give recovery the same priority as training", "Adaptation happens between workouts. Good sleep and manageable weekly volume sustain steady progress.", "CDC injury-prevention recommendations", "https://www.cdc.gov/Mmwr/preview/mmwrhtml/rr4902a3.htm"),
        ("Choose equipment you can use safely", "Barbells, machines, bands, dumbbells, and bodyweight can all be effective. Choose what fits your location and confidence, then raise the challenge over time instead of assuming advanced equipment is required.", "ACSM resistance-training guidelines", "https://acsm.org/resistance-training-guidelines-update-2026/"),
    ]

    search = st.text_input("Search a term", placeholder="Try unilateral, sets, or progressive overload").strip().lower()
    categories = ["Workout Basics", "Movement Terms", "Plan Structure", "Progression", "Workout Tips"]
    tabs = st.tabs(categories)

    matches = 0
    for category, tab in zip(categories, tabs):
        with tab:
            if category == "Workout Tips":
                entries = [tip for tip in workout_tips if not search or search in " ".join(tip[:-1]).lower()]
                if not entries:
                    st.caption("No matching tips in this section.")
                    continue
                for title, explanation, source_name, source_url in entries:
                    matches += 1
                    with st.expander(title):
                        st.write(explanation)
                        st.markdown(f"Source: [{source_name}]({source_url})")
                continue
            entries = [item for item in glossary if item[0] == category and (not search or search in " ".join(item[1:]).lower())]
            if not entries:
                st.caption("No matching terms in this section.")
                continue
            for _, term, definition, example in entries:
                matches += 1
                with st.expander(term):
                    st.write(definition)
                    st.caption(f"Example: {example}")

    if search and not matches:
        st.info("No matching term found. Try a broader word such as 'movement', 'rest', or 'recovery'.")

    st.warning("This guide is educational and does not replace advice from a qualified health or fitness professional. Stop an exercise if you feel pain.")


# =============================================================================
# ROUTER - show the page named in st.session_state.page, then save progress
# =============================================================================
pages = {
    'home': page_home,
    'profile': page_profile,
    'loading': page_loading,
    'plan': page_plan,
    'exercise_detail': page_exercise_detail,
    'feedback': page_feedback,
    'progress': page_progress,
    'learn': page_learn,
    'relevance': page_relevance,
}

apply_navigation_scroll()
pages.get(st.session_state.page, page_home)()
autosave()
