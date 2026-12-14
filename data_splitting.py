"""
data_splitting.py
Splits the data into training, (validation,) and test rows BEFORE any preparation, so preparation steps can only
learn from the training rows. After the split, st.session_state.df holds the training rows (target included), and the
validation/test rows stay raw in st.session_state['split'] (schemas.SplitState). update_split_sets prepares them by
replaying the steps recorded after the split (recipe.prepare_held_out) and builds X_train, y_train, X_test, ...
"""

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from utils import short_list
from data_check import near_leaks, NEAR_LEAK, identifier_columns, row_keys
from typing import NamedTuple
from recipe import record_step, blank_mask, prepare_held_out, StepProblem
from schemas import RecipeStep, SplitSets, SplitSettings, SplitState

SEED: int = 42      # random_state of every split: the same data and sizes always give the same rows in each set

def display_splitting_options(df: pd.DataFrame) -> tuple[str | None, str]:
    # Returns (target column, chosen split: "Select", "Train and Test" or "Train, Validation, and Test")
    st.markdown("### Data Splitting", unsafe_allow_html=True)
    
    target, sets = None, None
    col1, col2 = st.columns(2)
    with col1:
        target = st.selectbox("Select Target Variable", df.columns.tolist(), key='target', help="Target Variable is the variable that you want to predict.")
        st.session_state['target_variable'] = target
    with col2:
        sets = st.selectbox("Select The Split Sets", ["Select", "Train and Test", "Train, Validation, and Test"], key='sets', help="Train Set is the data used to train the model. Validation Set is the data used to validate the model. Test Set is the data used to test the model.")
        st.session_state['split_sets'] = sets

    # Warn (but don't remove) when a feature is almost identical to the target
    suspicious = near_leaks(df, target) if target is not None else []
    if suspicious:
        st.warning(f"{short_list([str(c) for c in suspicious])} {'is' if len(suspicious) == 1 else 'are'} at least {NEAR_LEAK:.0%} correlated "
                   f"with the target **`{target}`**. A feature this close to the target is often built from it, or recorded after it is "
                   "known, and won't be available when predicting new data. If so, delete it after splitting, in "
                   "**Exploratory Data Analysis → Delete Columns** (it is then removed from the test rows too); if not, you can keep it.")

    return target, sets

def remove_target_leaks(df: pd.DataFrame, target: str) -> list[str]:
    # Returns the names of the removed columns (df is changed in place)
    # Features 100% correlated with the target give the answer away, so remove them before splitting
    if not pd.api.types.is_numeric_dtype(df[target]):
        return []
    features = df.drop(columns=target).select_dtypes(include=[np.number, 'bool']).astype(float)
    corr = features.corrwith(df[target].astype(float))
    leaks = corr[np.isclose(corr.abs(), 1.0)].index.tolist()
    if leaks:
        df.drop(columns=leaks, inplace=True)
        record_step({"op": "drop_columns", "columns": list(leaks), "label": f"Removed {list(leaks)} (100% correlated with the target)"})
        st.session_state['df'] = df
    return leaks

def show_removed_leaks(leaks: list[str], target: str) -> None:
    if leaks:
        st.warning(f"The features **`{leaks}`** are 100% correlated with the target **`{target}`**, so they would give the answer away "
                   "and the model wouldn't learn anything useful. They have been removed from the dataset.")

def data_fingerprint(df: pd.DataFrame) -> tuple[tuple[str, ...], tuple[str, ...], int]:
    # (column names, dtypes, one number computed from every value)
    # Changes whenever any value, column name or dtype changes
    return (tuple(map(str, df.columns)), tuple(map(str, df.dtypes)), int(pd.util.hash_pandas_object(df, index=True).sum()))

def clear_trained_model() -> None:
    # A model (and its predictions/metrics) belongs to the prepared data it was trained on
    st.session_state['trained_model'] = None
    st.session_state['trained_model_bool'] = False
    st.session_state['lst_models_predictions'] = []
    st.session_state['models_with_eval'] = {}
    st.session_state['metrics_df'] = pd.DataFrame()
    st.session_state['perm_importance'] = None
    st.session_state['automl_leaderboard'] = None
    for key in ('y_pred_train', 'y_pred_val', 'y_pred_test'):
        st.session_state[key] = None

def plain_column_names(*frames: pd.DataFrame) -> None:
    # *frames: any number of DataFrames, changed in place
    # scikit-learn 1.4.2 (used inside FLAML) can't read pandas 3's text-typed column names,
    # so the split data stores its column names as plain Python objects
    for frame in frames:
        frame.columns = pd.Index(list(frame.columns), dtype=object)


# ---- Making the split -------------------------------------------------------------------------------------------

class RowsLeftOut(NamedTuple):
    # Rows of the data that were put in no set at all (make_split)
    no_target: int      # rows without a target value: they can't be used to train or to score the model
    repeats: int        # rows that repeat another row apart from the ID columns (only when remove_repeats is chosen)

def make_split(data: pd.DataFrame, settings: SplitSettings, steps_at_split: int) -> tuple[SplitState, RowsLeftOut]:
    # data: every row at the moment of splitting
    # Only decides which rows go where (no Streamlit here, so it is easy to test)
    data = data.reset_index(drop=True)      # row labels 0, 1, 2, ...: unique, so every row can be found by its label
    target = settings["target"]
    keep = ~(data[target].isna() | blank_mask(data[target]))
    no_target = int((~keep).sum())

    # One number per row from its values without the ID columns: rows that look the same get the same number
    keys = row_keys(data, settings["ignored_columns"])
    repeats = 0
    if settings["remove_repeats"]:
        repeated = keys[keep].duplicated()          # the first row of each look-alike group is kept
        keep[repeated.index[repeated]] = False
        repeats = int(repeated.sum())

    # Grouped split: the groups (one per distinct row) are split, not the rows, so look-alike rows always land in the
    # same set and a copy can never be in both the training and the test rows
    keys = keys[keep]
    groups = keys.unique()
    train_groups, rest = train_test_split(groups, train_size=settings["train_size"], random_state=settings["seed"])
    if settings["sets"] == "Train and Test":
        val_groups, test_groups = None, rest
    else:
        # The validation share of what is left after the training rows, e.g. 0.15 / 0.30 = half of the rest
        val_groups, test_groups = train_test_split(rest, train_size=settings["val_size"] / (1.0 - settings["train_size"]),
                                                   random_state=settings["seed"])
    # The rows of each set, in their original order (so "the row above" is still the row above, e.g. for ffill)
    rows_of = lambda chosen: keys.index[keys.isin(chosen)]
    split: SplitState = {"settings": settings, "data": data, "train_index": rows_of(train_groups),
                         "val_index": None if val_groups is None else rows_of(val_groups),
                         "test_index": rows_of(test_groups), "steps_at_split": steps_at_split}
    return split, RowsLeftOut(no_target, repeats)

def apply_split(base: pd.DataFrame, settings: SplitSettings) -> tuple[RowsLeftOut, list[str]]:
    # base: the data to split (when splitting again: the data as it was at the previous split)
    # Returns (rows put in no set, columns removed as 100% target leaks)
    ss = st.session_state
    target = settings["target"]
    old: SplitState | None = ss.get('split')
    if old is not None:
        # Splitting again: the preparation steps learned from the old training rows, so start the preparation over
        ss['recipe'] = list(ss['recipe'][:old["steps_at_split"]])

    split, left_out = make_split(base, settings, steps_at_split=len(ss['recipe']))
    # Recorded after steps_at_split, but as "rows" steps they are never replayed (the rows are simply in no set)
    if left_out.no_target:
        record_step({"op": "rows", "label": f"Left out {left_out.no_target} rows with no value in the target {target}"})
    if left_out.repeats:
        apart = f" apart from {settings['ignored_columns']}" if settings["ignored_columns"] else ""
        record_step({"op": "rows", "label": f"Removed {left_out.repeats} rows that repeat another row{apart}"})

    ss['split'] = split
    ss['df'] = split["data"].loc[split["train_index"]].copy()      # from now on, df holds the training rows only
    # Undo can't go back past the split: the copies kept before it hold the validation and test rows too
    ss['undo_history'] = []
    ss['sets_fingerprint'] = None       # build X_train, X_test, ... again (update_split_sets)

    # Learned from the training rows only, and recorded after the split, so it is replayed on the validation/test rows
    leaks = remove_target_leaks(ss['df'], target)
    return left_out, leaks

def split_ui(base: pd.DataFrame, settings: SplitSettings) -> None:
    ss = st.session_state
    if ss.get('split') is not None:
        # The warning about splitting again belongs here, but the preparation sections run below this one: a step applied
        # in this run isn't recorded yet. So keep an empty spot here; update_split_sets fills it at the end of the run
        ss['resplit_notice'] = st.empty()
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        clicked = st.button("Split Data", type="primary", use_container_width=True)
    if not clicked:
        return
    left_out, leaks = apply_split(base, settings)
    split: SplitState = ss['split']
    st.success("Data Splitting Done! The preparation sections now change the **training rows only**; the validation "
               "and test rows are prepared later with the values learned from them.")
    if left_out.no_target:
        st.info(f"**{left_out.no_target}** rows have no value in the target **`{settings['target']}`**, so they were left out.")
    if left_out.repeats:
        st.info(f"**{left_out.repeats}** rows repeated another row, so they were removed.")
    show_removed_leaks(leaks, settings["target"])

    sets = [("Train", split["train_index"]), ("Validation", split["val_index"]), ("Test", split["test_index"])]
    sets = [(name, index) for name, index in sets if index is not None]
    total = sum(len(index) for _, index in sets)
    for col, (name, index) in zip(st.columns(len(sets)), sets):
        with col:
            rows = split["data"].loc[index]
            # Look-alike rows move together, so the shares can differ a little from the sizes chosen
            st.write(f"**{name}**: {len(rows):,} rows ({len(rows) / total:.1%})")
            st.download_button(f"Download {name} Set (raw)", lambda r=rows: r.to_csv(index=False).encode('utf-8'),
                               f"{name.lower()}.csv", "text/csv", key=f"download_{name.lower()}_set", on_click="ignore")

class RepeatPreview(NamedTuple):
    # What the Data Splitting section shows about repeated rows before splitting
    ids: list[str]          # the ID columns left out when comparing rows
    repeats: int            # rows that repeat another row apart from the ID columns (look-alikes and complete copies)
    complete_copies: int    # rows identical to another row in EVERY column, IDs included: almost certainly uploaded twice

def repeat_preview(base: pd.DataFrame, target: str) -> RepeatPreview:
    # Kept in the session until the data or the target changes (hashing every row on every click would be wasteful)
    key = (base.shape, tuple(map(str, base.columns)), len(st.session_state.get('recipe') or []), target,
           st.session_state.get('split') is None)
    saved = st.session_state.get('repeat_preview')
    if saved is None or saved[0] != key:
        ids = [c for c in identifier_columns(base) if c != target]
        saved = (key, RepeatPreview(ids, int(row_keys(base, ids).duplicated().sum()), int(row_keys(base).duplicated().sum())))
        st.session_state['repeat_preview'] = saved
    return saved[1]

def split_data(df: pd.DataFrame) -> None:
    # df: the current data. After a split, the choices below apply to the data as it was at that split
    st.session_state.pop('resplit_notice', None)    # a spot from an earlier run can't be drawn in any more
    split: SplitState | None = st.session_state.get('split')
    base = split["data"] if split is not None else df
    target, sets = display_splitting_options(base)

    if not (target and sets in ("Train and Test", "Train, Validation, and Test")):
        return
    chosen_sets: SplitSets = sets

    if chosen_sets == "Train and Test":
        col1, col2 = st.columns(2)
        with col1:
            train_size = st.number_input("Train Size", min_value=0.05, max_value=0.95, value=0.7, step=0.05, key="train_size")
        val_size = 0.0

    else:
        col1, col2, col3 = st.columns(3)
        with col1:
            train_size = st.number_input("Train Size", min_value=0.5, max_value=0.9, value=0.7, step=0.05, key="train_size_3")

        # keep validation within [0.05, remaining-0.05] so test stays >= 0.05
        remaining = 1.0 - train_size
        val_min = 0.05
        val_max = max(val_min, remaining - 0.05)
        val_default = max(val_min, min(0.15, val_max))      # a default that's always valid
        with col2:
            val_size = st.number_input("Validation Size", min_value=val_min, max_value=val_max, value=val_default,
                                       step=0.05, key="val_size")
        with col3:
            st.markdown("### Sizes")
            st.write(f"Train: {train_size:.2f}")
            st.write(f"Validation: {val_size:.2f}")
            st.write(f"Test: {1.0 - train_size - val_size:.2f}")

    # Repeated rows: compared without the ID columns, because two entries of the same record may differ only in their
    # generated ID. Ticked by default only when some rows are complete copies (every column the same, IDs included):
    # those were almost certainly uploaded twice. Look-alikes alone are often different records (e.g. Titanic siblings
    # on one ticket), so then removing them is the user's choice
    ids, n_repeats, n_copies = repeat_preview(base, target)
    found = f"{n_repeats:,} found" + (f", {n_copies:,} of them complete copies" if n_copies else "")
    remove_repeats = st.checkbox(f"Remove repeated rows ({found})", value=n_copies > 0, key="remove_repeats",
                                 help="Tick this if the repeated rows are the same record saved twice. Leave it unticked if "
                                      "your data can have different records with the same values (e.g. two passengers "
                                      "with the same details). Either way, rows that look the same always go into the "
                                      "same set, so a copy is never in both the training and the test rows.")
    if ids:
        st.caption(f"Rows are compared without the ID columns {short_list([str(c) for c in ids])}.")

    settings: SplitSettings = {"target": target, "sets": chosen_sets, "train_size": float(train_size),
                               "val_size": float(val_size), "test_size": float(1.0 - train_size - val_size), "seed": SEED,
                               "ignored_columns": ids, "remove_repeats": remove_repeats}
    split_ui(base, settings)


# ---- The sets the model is trained and scored on ----------------------------------------------------------------

def build_sets(split: SplitState, df: pd.DataFrame, recipe: list[RecipeStep]) -> str | None:
    # df: the prepared training rows; recipe: every recorded step
    # Sets X_train, y_train, X_val, y_val, X_test, y_test in the session. Returns a problem message, or None when all is well
    ss = st.session_state
    for key in ('X_train', 'X_val', 'X_test', 'y_train', 'y_val', 'y_test'):
        ss[key] = None
    ss['held_out_removed'] = {}
    target = split["settings"]["target"]
    if target not in df.columns:
        return f"The target **`{target}`** is no longer in the data. Undo the step that removed it, or split the data again."

    steps = recipe[split["steps_at_split"]:]        # the steps that learned from the training rows
    removed: dict[str, dict[int, str]] = {}          # set name -> {row label: why it was left out}
    prepared: dict[str, pd.DataFrame] = {}
    for name, index in (("Validation", split["val_index"]), ("Test", split["test_index"])):
        if index is None:
            continue
        try:
            rows, problems = prepare_held_out(split["data"].loc[index], steps)
        except StepProblem as e:
            return f"The {name.lower()} rows couldn't be prepared: {e}"
        missing = [c for c in df.columns if c not in rows.columns]
        if missing:
            return f"The {name.lower()} rows couldn't be given the columns {short_list([str(c) for c in missing])}."
        if rows.empty:
            return f"None of the {name.lower()} rows could be prepared, so the model can't be scored. Split the data again."
        prepared[name] = rows[list(df.columns)]      # the same columns, in the same order, as the training rows
        if problems:
            removed[name] = problems

    ss['X_train'], ss['y_train'] = df.drop(columns=target), df[target]
    if "Validation" in prepared:
        ss['X_val'], ss['y_val'] = prepared["Validation"].drop(columns=target), prepared["Validation"][target]
    ss['X_test'], ss['y_test'] = prepared["Test"].drop(columns=target), prepared["Test"][target]
    plain_column_names(*(ss[k] for k in ('X_train', 'X_val', 'X_test') if ss[k] is not None))
    ss['held_out_removed'] = removed
    return None

def update_split_sets() -> None:
    # Called on every run after the split section. Rebuilds the sets only when the training rows or the steps have changed
    # (replaying the steps on every run would waste time and memory), and shows what happened
    ss = st.session_state
    split: SplitState | None = ss.get('split')
    if split is None or ss.get('df') is None:
        return
    # Drawn now, after the preparation sections, so a step applied in this run is counted (see split_ui)
    notice = ss.pop('resplit_notice', None)
    steps_after = len(ss['recipe']) - split["steps_at_split"]
    if notice is not None and steps_after > 0:
        notice.warning(f"Splitting again starts the preparation over: the {steps_after} step{'s' if steps_after != 1 else ''} applied after "
                       "the last split learned from its training rows, so they will be removed.")
    # The rest of the app reads these two keys: keep them matching the split that was actually made
    ss['target_variable'], ss['split_sets'] = split["settings"]["target"], split["settings"]["sets"]

    key = (data_fingerprint(ss['df']), len(ss['recipe']))
    if ss.get('sets_fingerprint') != key:
        if ss.get('trained_model_bool'):
            ss['model_outdated'] = True     # shown once below
        clear_trained_model()               # a model belongs to the prepared data it was trained on
        ss['sets_problem'] = build_sets(split, ss['df'], ss['recipe'])
        ss['sets_fingerprint'] = key

    if ss.pop('model_outdated', False):
        st.info("The data has changed since the model was trained, so that model was removed. Please train again.")
    if ss.get('sets_problem'):
        st.error(ss['sets_problem'])
        return
    for name, problems in ss['held_out_removed'].items():
        with st.expander(f"{len(problems):,} {name.lower()} rows couldn't be prepared and were left out"):
            st.dataframe(pd.DataFrame({"Row": list(problems), "Reason": list(problems.values())}), hide_index=True)
