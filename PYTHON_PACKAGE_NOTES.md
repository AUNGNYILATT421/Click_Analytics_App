# Notes: turning Click Analytics into the Python package `sureml` (PyPI)

Written for a new Claude Code session, run in a new folder, together with the project owner.
Read the whole file before starting. Work **one step at a time**, and stop after each step so the owner can check it.

---

## 0. Background

**What the project is.** Click Analytics is a no-code AutoML web app built with Streamlit and FLAML.

- Source project: `/Users/eziokenway/Desktop/Click_Analytics_App`. **Never edit this folder.** It is the live app on Streamlit Community Cloud and the subject of a thesis.
- License: MIT (copyright AUNGNYILATT421). Keep the same license in the package.
- Python: 3.12 is the version everything is tested on. `runtime.txt` and `requirements.txt` hold exact pins.
- Tests: 20 pytest tests in `tests/`. They drive `app.py` through `streamlit.testing.v1.AppTest`.

**The goal.** A package on pypi.org named **`sureml`** that offers two things:

1. **A library.** People call it from their own code, for example `from sureml import train, predict`, with no Streamlit and no browser.
2. **The web app.** A `sureml` command opens the existing interface.

**Naming.** The owner chose `sureml` (pip name, import name and command name) because library users don't click, and because the tool's strength is results you can trust: it blocks leakage, ID columns and similar mistakes.
- Inside the package, the web app may keep the name **Click Analytics**, for example "the Click Analytics web app, included in sureml". The thesis uses that name.
- Change the title shown in the app only if the owner asks.

**The main job is to separate the logic from the Streamlit interface.** Most modules currently mix the two, and the library must not import Streamlit at all.

### Rules for the session

- Before the first step, copy the source project into the new folder: everything except `my_venv/`, `__pycache__/`, `.pytest_cache/`, `senior_project_thesis/` and `.git/`. All later work happens on that copy.
- Do one step per turn and report what changed. The tests must pass at the end of every step.
- **Do not run git commit or push, create a GitHub repo, or upload anything to TestPyPI or PyPI** unless the owner asks in that turn. The owner does git and uploads.
- Ask before installing system software. Python packages go into a virtual environment inside the new folder.
- Resource limit: everything must run on an 8 GB M2 MacBook Air, and the app must still fit Streamlit Community Cloud's memory limit. Don't add heavy dependencies.
- Keep behaviour identical. This is a refactor, not a redesign. Any change in behaviour must be agreed with the owner first.

---

## 1. Inventory of the current code

All modules sit at the top level of the project and import each other by bare name, for example `from prediction import ...`.

| Module | Lines | `st.` calls | What it holds |
|---|---|---|---|
| `app.py` | 776 | 184 | Main page. Uses `from model_building import *`, and the metric sections repeat inline `from sklearn.metrics import ...` imports. |
| `eda_module.py` | 514 | 123 | EDA charts and tables. Mostly interface; `convert_column` and `parse_row_indices` are pure logic. |
| `model_building.py` | 429 | 70 | Training. Mixed: see the notes below the table. |
| `prediction.py` | 311 | 47 | Mixed. `build_row`, `build_rows`, `predict_frame`, `predict_table`, `typical_values` and `explain_row` are mostly logic; the `show_*` functions and `predict_file` are interface. |
| `missing_values_handler.py` | 264 | 51 | Mixed. `fill_mean_median`, `blank_mask` and `format_row_ranges` are logic. |
| `data_splitting.py` | 249 | 78 | Mixed. `remove_target_leaks`, `data_fingerprint` and `plain_column_names` are logic; the `*_ui` functions and `split_data` are interface. |
| `recipe.py` | 203 | 1 | Records preparation steps and replays them on new rows (`build_input_schema`, `required_inputs`, `prepare_row`, `prepare_rows`). Mostly logic, so it belongs in the core. |
| `scaling_functions.py` | 190 | 38 | `recommend_scaling`, `scaling_recommendations` and `overall_scaling_recommendation` are logic; `display_scaling_options(st, df)` is interface. |
| `CTGD.py` | 168 | 48 | Categorical encoding. `apply_encoding(df, features, method, st)` takes `st` as a parameter and needs splitting. |
| `transformation_functions.py` | 153 | 32 | Mixed. |
| `project_file.py` | 132 | 1 | Save and open projects (`project_bytes`, `load_project`, `ProjectError`). Parquet plus JSON in a zip, with no pickle. Logic. |
| `data_check.py` | 112 | 13 | `find_data_issues`, `near_leaks` and `class_balance` are logic; `show_data_check` is interface. |
| `cross_validation.py` | 106 | 10 | `run_cross_validation`, `untrained_copy` and `best_config_estimator` are logic; `show_cross_validation` is interface. |
| `feature_engineering.py` | 106 | 27 | Mostly interface. |
| `undo.py` | 81 | 13 | Undo checkpoints kept in session state. Interface only. |
| `guide.py` | 52 | 11 | Sidebar checklist. Interface only. |
| `predict_with_bundle.py` | 37 | 0 | Command-line prediction with a downloaded model. Becomes a package command. |
| `data_loading.py` | 17 | 0 | `load_data` reads CSV, XLSX and XLS. Logic. |
| `session_state.py`, `config.py`, `progress_bar.py`, `utils.py` | small | | Interface helpers. |

**Notes on `model_building.py`:**

- `find_training_problems`, `model_bundle`, `model_bytes`, `flaml_metric`, `automl_leaderboard`, `auc_score` and `add_training_preprocessing` are logic, but some read `st.session_state`. Change them to take that data as parameters.
- `fit_and_store` trains, shows a spinner and writes to `st.session_state`. Split it into a pure `train(...)` in the core and a thin interface wrapper.
- `run_one_search_at_a_time` and `_user_still_connected` are the multi-user training queue. **Read the FLAML section below before touching them.**

**Other things to know:**

- **The training queue and FLAML.** FLAML's search keeps global state, so two `AutoML.fit` calls running at the same time in one process break each other: one raises `StopIteration` and the other stops early. The app solves this with a `threading.Lock` plus a waiting message.
  - In the package, put a **plain lock in the core** (no Streamlit) so that library users running threads are protected too.
  - Keep the waiting message and the disconnect check (`st.stop()`) in the interface layer.
  - Use one shared lock for both. Don't wrap a lock inside another lock and deadlock.
- **The model download format.** Keep the format string `"click-analytics-model"` exactly as it is, even though the package is now named sureml. Changing it would break models already downloaded from the web app. It is a joblib `.pkl` dict with `"format": "click-analytics-model"` and the keys `model`, `needed_inputs`, `input_schema`, `recipe`, `model_columns`, `problem_type` and `target`.
  - Keep this format so that models downloaded from the web app load in the library.
  - Always keep the warning that loading a `.pkl` can run code, so users should only load models they made themselves.
- **Sample datasets** (Breast Cancer, Wine, Diabetes) come from `sklearn.datasets`, so there are no data files to ship.
- **`df.csv`** sits in the project root. Ask the owner what it is before deciding whether it belongs in the package. It probably doesn't.
- **Assets.** The app opens `./assets/logo.png` by a relative path, which is why `tests/conftest.py` runs `os.chdir(ROOT)`. Inside a package, load the file with `importlib.resources` instead.
- **The 20 tests** load the app by its path (`APP = ROOT/app.py`) and import modules by bare name, for example `from prediction import build_rows`. Update both when the layout changes.

---

## 2. Target layout

```
sureml/                          # new project folder
├── pyproject.toml
├── README.md                    # library usage + app usage
├── LICENSE                      # MIT, copied
├── CHANGELOG.md
├── src/
│   └── sureml/
│       ├── __init__.py          # public API + __version__
│       ├── core/                # NO streamlit import anywhere in here
│       │   ├── loading.py       # load_data
│       │   ├── checks.py        # find_data_issues, near_leaks, class_balance, remove_target_leaks
│       │   ├── preparation.py   # missing values, encoding, scaling, transformations (pure functions)
│       │   ├── recipe.py        # schema + replay of preparation steps
│       │   ├── splitting.py     # train/test and train/val/test split
│       │   ├── training.py      # train(), the FLAML lock, leaderboard, metrics
│       │   ├── evaluation.py    # metrics, cross-validation, permutation importance
│       │   ├── prediction.py    # predict, explain, bundle save/load
│       │   └── project.py       # project zip save/load
│       ├── app/                 # Streamlit interface, imports from core
│       │   ├── main.py          # former app.py
│       │   ├── ...              # former show_*/display_* functions
│       │   └── assets/logo.png
│       └── cli.py               # `sureml` and `sureml predict`
└── tests/
    ├── core/                    # new: pure-function tests, no Streamlit
    └── app/                     # the existing 20 AppTest tests, paths updated
```

- **Import name:** `sureml`. Never `click`, which is a widely used library that Streamlit itself depends on.
- **Distribution name:** `sureml`. It was free on PyPI on 2026-12-08, but a name is reserved only by the first real upload. Check again before Step 1 and before Step 9 (`curl -s -o /dev/null -w "%{http_code}" https://pypi.org/pypi/sureml/json`, where 404 means free). If it has been taken, agree another name with the owner. Runner-up names that were free then: `trainwise`, `guardml`.

---

## 3. Steps

Each step ends with: **all tests pass, the app runs (`streamlit run`), and you report to the owner.**

### Step 1: Copy and set up the environment
- Copy the project as described in section 0.
- Create the virtual environment with `python3.12 -m venv .venv`, then run `pip install -r requirements.txt -r requirements-dev.txt`.
- Run `python -m pytest -q`. Expect **20 passed**. This is the baseline.
- **Done when:** the baseline passes in the new folder.

### Step 2: Move into the `src/` layout (no logic changes)
- Move every module into `src/sureml/` and change the bare imports to package imports, for example `from sureml.prediction import ...`.
- Replace `from model_building import *` with explicit imports.
- Load `logo.png` through `importlib.resources`.
- Add a minimal `pyproject.toml` (see section 4) and run `pip install -e .`.
- Update `tests/conftest.py` (the path to the app, no more `chdir`) and the test imports.
- **Done when:** 20 passed, and `streamlit run src/sureml/app/main.py` behaves exactly as before.

### Step 3: Separate logic from interface, one area per turn
Do these in order, and run the tests after each one:
1. Data loading and data checks, including leakage removal.
2. Preparation: missing values, encoding (`CTGD.py`), scaling, transformations, feature engineering, and the recipe.
3. Splitting.
4. Training: `train()`, the FLAML lock, the leaderboard and `model_bundle`.
5. Evaluation: metrics, cross-validation and permutation importance. Also turn the repeated metric code in `app.py` into one function.
6. Prediction and explanation, bundle save/load, and project save/load.

The pattern for each area:
- Core functions take plain inputs (DataFrames, column names, settings) and return results. They must **not** read or write `st.session_state`, draw anything, call `st.stop()`, or print.
- Report problems by raising a clear exception, such as `SureMLError` or a subclass, or by returning a result object. The interface catches these and shows `st.error`.
- The interface function calls the core function and shows the result.
- Add pure tests in `tests/core/` for every core function you create.

**Done when:** `grep -rn "streamlit" src/sureml/core` finds nothing, and both test folders pass.

### Step 4: Public API
Expose a small, stable set in `sureml/__init__.py`. A first draft, to agree with the owner:

```python
from sureml import (
    load_data,        # path/URL/file -> DataFrame
    check_data,       # DataFrame -> list of issues (IDs, constants, leaks, duplicates ...)
    split,            # df, target, sizes -> train/test (or train/val/test)
    train,            # X_train, y_train, problem_type=None, metric=None, time_budget=60, models=None -> TrainResult
    evaluate,         # TrainResult/model, X_test, y_test -> metrics dict
    cross_validate,   # model, X, y -> mean/std per fold
    predict,          # model or bundle, new raw DataFrame -> predictions (+ Problem column)
    save_model, load_model,   # the "click-analytics-model" .pkl format, compatible with the web app (keep this string as it is)
)
__version__ = "0.1.0"
```

- `TrainResult` should hold at least `model`, `leaderboard`, `problem_type`, `metric` and `best_estimator`.
- Add type hints and docstrings to every public function. Anything not exported counts as private.
- Add a `tests/core/test_public_api.py` that runs a short end-to-end flow on Breast Cancer (classification) and Diabetes (regression) with a small `time_budget`, such as 5–10 s.

### Step 5: Command-line entry points
- `sureml` (or `sureml app`) starts the web app. Run it in-process with `streamlit.web.cli` (`sys.argv = ["streamlit", "run", <path to main.py>] + extra args`, then call `stcli.main()`), or use a subprocess. Find the file path with `importlib.resources.files("sureml.app") / "main.py"`.
- `sureml predict model.pkl new.csv out.csv` replaces `predict_with_bundle.py`. Keep its messages and the `.pkl` warning.
- Use `argparse`. Don't add the `click` library just for this.

### Step 6: Packaging metadata and dependencies
- Fill in `pyproject.toml` (section 4).
- Turn the exact pins into **tested ranges**. Keep the known constraints:
  - `pillow<13`, because Streamlit 1.66 refuses Pillow 13.
  - While `numpy` stays below 2: `pyarrow<26`, because pyarrow 26+ needs NumPy 2 but doesn't declare it.
  - `scikit-learn` and `flaml` must stay compatible with each other. Test before widening either.
- **Python versions:** find the lowest Python supported by every dependency. pandas 3 needs a recent Python, so check its requirement. Test the lowest and the highest version you claim, and claim only what you tested.
- **Dependency split:**
  - core install: pandas, numpy, scikit-learn, flaml, joblib, pyarrow, openpyxl, xlrd, requests, lightgbm, xgboost;
  - extra `[app]`: streamlit, matplotlib, seaborn, plotly, wordcloud, pillow;
  - catboost: decide with the owner whether it goes in `[app]`, its own extra, or the core. Its install is heavy;
  - extra `[dev]`: pytest, build, twine.
- If a module in the core needs an optional dependency, import it inside the function and raise a clear error message when it is missing.

### Step 7: README, changelog, version
- Write the README:
  - install commands (`pip install sureml` for the library, `pip install "sureml[app]"` for the web app);
  - a library quick start with the Breast Cancer example;
  - how to start the app;
  - the model-file security warning;
  - a link to the live web app, if the owner wants it;
  - the license.
- Start `CHANGELOG.md` with `0.1.0`.
- Keep the version in one place only: `__init__.py` or `pyproject.toml`, read by the build backend.

### Step 8: Build and test the package like a stranger would
```bash
python -m pip install build twine
python -m build                      # creates dist/*.whl and dist/*.tar.gz
twine check dist/*
python -m venv /tmp/sureml-clean && /tmp/sureml-clean/bin/pip install "dist/sureml-0.1.0-py3-none-any.whl[app]"
/tmp/sureml-clean/bin/python -c "import sureml; print(sureml.__version__)"
/tmp/sureml-clean/bin/sureml        # app opens; check logo, sample data, train, predict
```
- Open the wheel with `unzip -l` and check that `logo.png` is inside, and that no `tests/`, `.venv/`, `df.csv` or thesis files are.
- Also test a **core-only** install, without `[app]`. `import sureml` must work without Streamlit installed.

### Step 9: Publish (the owner does this, or approves each command)
1. The owner creates accounts on https://test.pypi.org and https://pypi.org, turns on 2FA, and creates an API token. Tokens go only in `~/.pypirc` or are typed at the prompt. **Never write them into project files.**
2. TestPyPI: `twine upload --repository testpypi dist/*`, then install from TestPyPI in a clean environment: `pip install -i https://test.pypi.org/simple/ --extra-index-url https://pypi.org/simple/ "sureml[app]"`.
3. PyPI: `twine upload dist/*`.
4. **A version number can be uploaded only once.** Any fix needs a new version (0.1.1 and so on). Deleting a release doesn't free its number.
5. Optional, later: a GitHub Actions workflow with PyPI **Trusted Publishing**, so that no token is stored.

---

## 4. Starting `pyproject.toml`

Adjust the version ranges after testing (Step 6).

```toml
[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[project]
name = "sureml"
dynamic = ["version"]
description = "No-code AutoML: a Streamlit web app and a Python library for data checks, preparation, FLAML model search and prediction."
readme = "README.md"
license = "MIT"
license-files = ["LICENSE"]
authors = [{ name = "Aung Nyi Latt" }]
requires-python = ">=3.11"          # confirm in Step 6
classifiers = [
    "Programming Language :: Python :: 3",
    "Operating System :: OS Independent",
    "Intended Audience :: Science/Research",
    "Topic :: Scientific/Engineering :: Artificial Intelligence",
]
dependencies = [
    "pandas>=2.2",                  # confirm range
    "numpy>=1.26,<2",
    "pyarrow<26",
    "scikit-learn>=1.4,<1.5",       # widen only after testing with flaml
    "flaml>=2.7,<3",
    "joblib>=1.3",
    "lightgbm>=4",
    "xgboost>=2",
    "openpyxl>=3.1",
    "xlrd>=2",
    "requests>=2.28",
]

[project.optional-dependencies]
app = ["streamlit>=1.66,<2", "matplotlib>=3.8", "seaborn>=0.13", "plotly>=5", "wordcloud>=1.9", "pillow<13", "catboost>=1.2"]
dev = ["pytest>=8", "build", "twine"]

[project.scripts]
sureml = "sureml.cli:main"

[project.urls]
Homepage = "https://github.com/AUNGNYILATT421/<repo>"   # ask the owner

[tool.hatch.version]
path = "src/sureml/__init__.py"

[tool.hatch.build.targets.wheel]
packages = ["src/sureml"]

[tool.pytest.ini_options]
testpaths = ["tests"]
```

---

## 5. Final checklist before the PyPI upload

- [ ] `grep -rn "streamlit" src/sureml/core` finds nothing.
- [ ] `import sureml` works in an environment **without** Streamlit.
- [ ] Every test passes: the 20 original app tests plus the new core tests.
- [ ] `sureml` opens the app from a clean install, with the logo, sample data, training, evaluation, prediction and downloads all working.
- [ ] A model downloaded from the live web app loads and predicts with `sureml.load_model` and `predict`.
- [ ] Two threads calling `train()` at the same time both finish correctly, because the FLAML lock serialises them.
- [ ] `twine check dist/*` passes, and the wheel holds only package files plus `logo.png`.
- [ ] README, LICENSE and CHANGELOG are present, and the version is bumped.
- [ ] The TestPyPI install works before the real upload.
- [ ] The original project folder is unchanged.
