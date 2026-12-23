# Click Analytics: 30-Day Study Guide

Structure, design, and code. 19 December 2026 to 17 January 2027, about 2 hours a day.

## 1. The app in one minute

A signed-in user loads a table of data, cleans and prepares it, trains a model, and predicts new rows, all without writing code. Teams can share projects and models.

```
Sign in → Load → Check & explore → Prepare → Split → Train → Evaluate → Predict → Save / share
                                      │                                     ▲
                                      └──── every step is recorded (recipe) ┘
```

## 2. Structure

`app.py` (326 lines) is the entry point. It draws the page from top to bottom and calls one module for each section.

| Layer | Files | Job |
|---|---|---|
| Entry point | `app.py` | Page layout, order of sections, evaluation display |
| Setup and state | `config.py`, `session_state.py`, `utils.py`, `progress_bar.py` | Page settings, the remembered values and how to read or replace them |
| Shared types | `schemas.py` | The shape of the data passed between files |
| Accounts and teams | `login.py`, `teams_ui.py`, `team_store.py`, `team_projects.py`, `team_models.py`, `supabase_setup.sql` | Google sign-in, team screens, database, shared projects and models |
| Load and inspect | `data_loading.py`, `data_check.py`, `eda_module.py` | Read files, warn about problems, charts |
| Prepare | `missing_values_handler.py`, `CTGD.py`, `scaling_functions.py`, `transformation_functions.py`, `feature_engineering.py`, `data_splitting.py` | Clean, encode, scale, transform, split |
| Model | `model_building.py`, `cross_validation.py` | Train with FLAML, score, check stability |
| Predict | `recipe.py`, `prediction.py`, `predict_with_bundle.py` | Record steps, replay them on new data |
| Support | `undo.py`, `guide.py`, `project_file.py` | Undo, workflow checklist, save and open |
| Quality | `tests/`, `.github/workflows/tests.yml` | Automated tests (61 test functions) |

## 3. Four ideas to understand first

1. **Reruns.** Streamlit runs the whole script again after every click.
2. **Session state.** Anything that must survive a rerun is kept in `st.session_state`. Instead of many loose values, it now holds three objects (defined in `schemas.py`):

   | Object | Holds | Read with | Replace with |
   |---|---|---|---|
   | `WorkingData` | the data, the recorded steps, the undo history | `working_data()` | `set_working_data()` |
   | `DataSplit` | the Train / Validation / Test parts | `data_split()` | `set_data_split()` |
   | `TrainedRun` | the model, its settings, scores, predictions | `trained_run()` | `set_trained_run()` |

   **Why:** each object is replaced as a whole, so a model can never outlive the split it was trained on, and a split can never outlive its data.
3. **Record and replay.** Each preparation step is saved with the values learned from the training data. New rows go through the same steps. Example: if missing ages were filled with 28, a new row with no age also gets 28.
4. **Permissions live in one place.** `team_store.py` checks who may do what. The screens only call it.

## 4. Daily routine

1. **Use it** (20 min): try the feature in the app before reading its code.
2. **Read it** (60 min): for each function, write one line: what goes in, what comes out.
3. **Change it** (20 min): edit something small, or add `st.write()` to see a value. Undo the edit afterwards.
4. **Explain it** (20 min): close the files and answer the day's question aloud: **what, how, and why**.

Run the app with `streamlit run app.py`, and the tests with `python -m pytest`.

## 5. The 30 days

### Week 1: Structure and state

| Day | Date | Study | You pass if you can answer |
|---|---|---|---|
| ☐ 1 | Dec 19 | `README.md`. Use the whole app once. | What does the app do, step by step? |
| ☐ 2 | Dec 20 | Section 2 above; the `import` lines of each file. | Which file handles each section of the page? |
| ☐ 3 | Dec 21 | Streamlit basics: reruns, widgets, callbacks, session state. | Why does the script rerun on every click? |
| ☐ 4 | Dec 22 | `session_state.py`; `WorkingData`, `DataSplit`, `TrainedRun` in `schemas.py`. | Why are there three objects, and what resets what? |
| ☐ 5 | Dec 23 | `app.py` lines 1–124 (setup, sign-in, loading). | What happens from opening the page to having data? |
| ☐ 6 | Dec 24 | `app.py` lines 125–192 (data sections, split, training). | In what order are modules called, and why? |
| ☐ 7 | Dec 25 | **Review.** Draw the modules and how data moves between them. | Can you draw it from memory? |

### Week 2: Data code

| Day | Date | Study | You pass if you can answer |
|---|---|---|---|
| ☐ 8 | Dec 26 | `data_loading.py`, `data_check.py`. | Which problems are detected, and how? |
| ☐ 9 | Dec 27 | `eda_module.py`: read `convert_column` closely, skim the charts. | Why are some type conversions blocked? |
| ☐ 10 | Dec 28 | `missing_values_handler.py`. | When would you fill with mean, median, or mode? |
| ☐ 11 | Dec 29 | `CTGD.py`. | How do the three encodings differ? |
| ☐ 12 | Dec 30 | `scaling_functions.py`, `transformation_functions.py`. | How does the app decide what to recommend? |
| ☐ 13 | Dec 31 | `feature_engineering.py`, `data_splitting.py`. | How is a target leak detected? When is a split thrown away? |
| ☐ 14 | Jan 1 | **Review.** Follow one column from upload to the training set. | Which functions changed it? |

### Week 3: Model and prediction code

| Day | Date | Study | You pass if you can answer |
|---|---|---|---|
| ☐ 15 | Jan 2 | `model_building.py`: `find_training_problems`. | What stops training, and why? |
| ☐ 16 | Jan 3 | `model_building.py`: `fit_and_store`, `run_one_search_at_a_time`. | What does FLAML do? What if two users train at once? |
| ☐ 17 | Jan 4 | `app.py` lines 193–278; `evaluation_score` in `model_building.py`. | What does each metric mean, and where is it computed? |
| ☐ 18 | Jan 5 | `cross_validation.py`; `show_permutation_importance`. | Is the score stable? Which features matter? |
| ☐ 19 | Jan 6 | Recipe steps in `schemas.py`; `recipe.py`: `build_input_schema` to `feature_sources`. | What is saved for each step? |
| ☐ 20 | Jan 7 | `recipe.py`: `apply_step`, `prepare_rows`. | How is a new row prepared like the training data? |
| ☐ 21 | Jan 8 | `prediction.py`, `predict_with_bundle.py`. | Trace one prediction from the form to the result. |

### Week 4: Teams, support, and defense

| Day | Date | Study | You pass if you can answer |
|---|---|---|---|
| ☐ 22 | Jan 9 | `login.py`. | How does sign-in work? What if its settings are missing? |
| ☐ 23 | Jan 10 | `supabase_setup.sql`, `team_store.py`. | Who may do what, and where is that enforced? |
| ☐ 24 | Jan 11 | `teams_ui.py`, `team_projects.py`, `team_models.py`. | How does a project or model get shared with a team? |
| ☐ 25 | Jan 12 | `undo.py`, `guide.py`, `project_file.py`. | How does undo work? Why Parquet and JSON instead of pickle? |
| ☐ 26 | Jan 13 | `tests/conftest.py`, `tests/fake_supabase.py`, the workflow file. | How are tests run without a browser or a real database? |
| ☐ 27 | Jan 14 | **Design review.** Answer section 6 in your own words. | Can you give a reason and a drawback for each choice? |
| ☐ 28 | Jan 15 | Prepare a 5-minute demo. | Can you open the code behind each thing you show? |
| ☐ 29 | Jan 16 | **Mock defense** with a friend. | Which answers were weak? |
| ☐ 30 | Jan 17 | Study the weak answers again. Test the demo. Rest. | Can you answer them now? |

## 6. Design questions to expect

| Question | Core of a good answer |
|---|---|
| Why Streamlit? | Python only and quick to build. Drawback: the whole script reruns on every click. |
| Why split the code into many files? | Each file has one job, so it can be read, changed, and tested on its own. |
| Why three state objects instead of many loose values? | Each is replaced as a whole, so outdated results can't be left behind. |
| Why record preparation steps? | New data must be prepared with the values learned from the training data. |
| Why reject a category never seen in training? | Guessing would give a prediction that looks valid but isn't. |
| Why are searches run one at a time? | It protects the server's memory. Drawback: users may have to wait. |
| Why can't users upload a model file? | Loading a pickle file can run code. Only files this server wrote are loaded. |
| Why keep permission checks in `team_store.py`? | One place to get right, and it can be tested without the interface. |
| Why Google sign-in, and what if it isn't set up? | No passwords to store. If its settings are missing, nobody gets in. |
| What does `schemas.py` add? | It documents the shared data shapes and lets the editor catch typos. Python doesn't check them while running. |
| What would you improve? | Say one honest weakness, such as no usability study yet, and how you would address it. |
