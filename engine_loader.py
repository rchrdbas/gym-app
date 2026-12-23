"""
engine_loader.py
Loads the recommendation ENGINE from fitrecommend.py without starting the Streamlit app.

Why: fitrecommend.py is one Streamlit file. Importing it normally would try to draw the
pages. This loader replaces Streamlit with a small "fake" version and runs only the part
of the file ABOVE the "3. UI PAGES" line (knowledge base + engine functions).

Usage (from another script in the same folder):
    from engine_loader import load_engine
    eng = load_engine("fitrecommend.py")
    safe = eng.safety_filter(eng.exercise_kb, profile)
"""
import sys
import types
from pathlib import Path

UI_MARKER = "# 3. UI PAGES"


def default_app():
    """Prefer the app beside these scripts; use --app for a different file."""
    here = Path(__file__).resolve().parent
    for folder in (here, Path.cwd(), here.parent):
        for filename in ("fitrecommend (1).py", "gymapp.py", "fitrecommend.py"):
            candidate = folder / filename
            if candidate.is_file():
                return str(candidate)
        found = sorted(folder.glob("fitrecommend*.py"))
        if found:
            return str(found[0])
    return str(here / "fitrecommend (1).py")


class _SessionState(dict):
    """Behaves like st.session_state (both st.session_state.x and st.session_state['x'])."""
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as error:
            raise AttributeError(name) from error

    def __setattr__(self, name, value):
        self[name] = value


def _fake_streamlit():
    st = types.ModuleType("streamlit")

    def passthrough_decorator(func=None, **_kwargs):
        if func is None:
            return lambda f: f
        return func

    def do_nothing(*_args, **_kwargs):
        return None

    st.cache_data = passthrough_decorator
    st.cache_resource = passthrough_decorator
    st.session_state = _SessionState()
    st.secrets = {}
    for name in ["set_page_config", "markdown", "write", "error", "warning", "info",
                 "success", "caption", "toast"]:
        setattr(st, name, do_nothing)

    def flexible(*args, **_kwargs):
        # works as st.dialog("title") / st.fragment / st.rerun etc. for names not listed above
        if len(args) == 1 and callable(args[0]) and not _kwargs:
            return args[0]
        return lambda f: f
    st.__dict__["__getattr__"] = lambda name: flexible

    def stop():
        raise RuntimeError("The app called st.stop(): is exercise_kb_final.csv next to fitrecommend.py?")
    st.stop = stop
    return st


def load_engine(app_path="fitrecommend.py"):
    """Return a module object holding exercise_kb, safety_filter, rank_exercises,
    assemble_weekly_plan, LEVEL_RANK, SENIOR_AGE, TAG_TOO_HEAVY ... from the app file."""
    app_path = Path(app_path).resolve()
    source = app_path.read_text(encoding="utf-8")
    cut = source.find(UI_MARKER)
    if cut == -1:
        raise ValueError(f"Could not find the line '{UI_MARKER}' in {app_path.name}.")
    engine_source = source[:cut]

    real_streamlit = sys.modules.get("streamlit")
    sys.modules["streamlit"] = _fake_streamlit()
    try:
        engine = types.ModuleType("fitrecommend_engine")
        engine.__file__ = str(app_path)          # the app finds the CSV next to this path
        exec(compile(engine_source, str(app_path), "exec"), engine.__dict__)
    finally:
        if real_streamlit is not None:
            sys.modules["streamlit"] = real_streamlit
        else:
            sys.modules.pop("streamlit", None)
    return engine
