# Data leakage: the test rows must not influence anything the model or the preparation learns.
# The data is split first; every preparation step learns from the training rows only and is replayed on the test rows.
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from streamlit.testing.v1 import AppTest

import cross_validation as cv
from conftest import button, new_app, split, titanic_like
from data_check import identifier_columns, row_keys
from data_splitting import make_split
from schemas import SplitSettings, SplitState


# ---- Helpers: drive the preparation sections like a user ---------------------------------------------------------

def fill_missing(at: AppTest, cols: list[str], strategy: str) -> None:
    # strategy: as shown in the app, e.g. "Fill with Median"
    at.run()
    m = [m for m in at.multiselect if m.label == "Select Features" and any("Default Feature" in o for o in m.options)][0]
    m.set_value(cols).run()
    [s for s in at.selectbox if s.label == "Select Missing Values Strategy"][0].select(strategy).run()
    at.button(key="missing_apply").click().run()


def scale(at: AppTest, cols: list[str], method: str) -> None:
    # method: as shown in the app, e.g. "MinMax Scaling"
    m = [m for m in at.multiselect if m.label == "Select Features" and m.key not in ("encoding_feat", "transformation features")
         and not any("Default Feature" in o for o in m.options)][0]
    m.set_value(cols).run()
    [s for s in at.selectbox if s.label == "Select Scaling"][0].select(method).run()
    at.button(key="scaling_apply").click().run()


def one_hot(at: AppTest, cols: list[str]) -> None:
    at.multiselect(key="encoding_feat").set_value(cols).run()
    at.selectbox(key="encoding").select("One Hot Encoding").run()
    at.button(key="encoding_apply").click().run()
    at.run()


def raw_rows(split_state: SplitState, set_name: str) -> pd.DataFrame:
    # set_name: "train_index", "val_index" or "test_index"; the rows of that set as they were at the split
    return split_state["data"].loc[split_state[set_name]]


def app_split_settings(data: pd.DataFrame, target: str) -> SplitSettings:
    # The settings the app uses for split(at, target): 70% training rows, Train and Test, the ID columns ignored
    return {"target": target, "sets": "Train and Test", "train_size": 0.7, "val_size": 0.0, "test_size": 0.3, "seed": 42,
            "ignored_columns": [c for c in identifier_columns(data) if c != target], "remove_repeats": False}


# ---- The page order -------------------------------------------------------------------------------------------------

def test_preparation_is_only_offered_after_the_split() -> None:
    at = new_app(titanic_like())
    headings = lambda: [m.value for m in at.markdown if m.value.startswith("### ")]
    assert "### Missing Values" not in headings() and "### Scaling" not in headings()
    assert any("Split the data first" in i.value for i in at.info)
    split(at, "Survived")
    assert "### Missing Values" in headings() and "### Scaling" in headings()


# ---- Values learned from the training rows only ------------------------------------------------------------------

def test_fill_value_is_learned_from_the_training_rows_only() -> None:
    at = new_app(titanic_like())
    split(at, "Survived")
    ss = at.session_state
    train_median = raw_rows(ss["split"], "train_index")["Age"].median()
    all_rows_median = ss["split"]["data"]["Age"].median()
    assert train_median != all_rows_median      # otherwise this test couldn't tell the two apart

    fill_missing(at, ["Age"], "Fill with Median")
    fill = [step for step in ss["recipe"] if step["op"] == "fill"][-1]
    assert fill["values"]["Age"] == pytest.approx(train_median)
    # The test rows' gaps get the training median too (replayed, not learned again from the test rows)
    was_missing = raw_rows(ss["split"], "test_index")["Age"].isna()
    assert was_missing.any()
    np.testing.assert_allclose(ss["X_test"].loc[was_missing[was_missing].index, "Age"].to_numpy(dtype=float), train_median)


def test_scaler_is_fitted_on_the_training_rows_only() -> None:
    # The largest Fare is put in a test row: a scaler fitted on all rows would use it as its maximum
    data = titanic_like()
    test_rows = make_split(data, app_split_settings(data, "Survived"), 0)[0]["test_index"]
    data.loc[test_rows[0], "Fare"] = 1000.0
    at = new_app(data)
    split(at, "Survived")
    ss = at.session_state
    train_fare, test_fare = raw_rows(ss["split"], "train_index")["Fare"], raw_rows(ss["split"], "test_index")["Fare"]
    assert test_fare.max() == 1000.0 and train_fare.max() < 1000.0

    scale(at, ["Fare"], "MinMax Scaling")
    scaler = [step for step in ss["recipe"] if step["op"] == "scale"][-1]["scaler"]
    assert scaler.data_min_[0] == train_fare.min() and scaler.data_max_[0] == train_fare.max()
    # The test rows are scaled with the training min/max, so they may fall outside 0-1: that is expected, not a bug
    expected = (test_fare - train_fare.min()) / (train_fare.max() - train_fare.min())
    np.testing.assert_allclose(ss["X_test"]["Fare"].to_numpy(dtype=float), expected.to_numpy(dtype=float))
    assert ss["X_test"]["Fare"].max() > 1      # the 1000 test row: above the training maximum


def test_categories_are_learned_from_the_training_rows_only() -> None:
    # A category that appears only in a test row must not get its own column: the training rows never had it
    data = titanic_like()
    test_rows = make_split(data, app_split_settings(data, "Survived"), 0)[0]["test_index"]
    row = next(i for i in test_rows if pd.notna(data.loc[i, "Embarked"]))
    data.loc[row, "Embarked"] = "Z"
    at = new_app(data)
    split(at, "Survived")
    ss = at.session_state
    assert row in ss["split"]["test_index"]      # the change above didn't move the row to another set

    one_hot(at, ["Embarked"])
    assert not any("Z" in str(c) for c in ss["df"].columns)
    assert list(ss["X_test"].columns) == list(ss["X_train"].columns)
    # The row is left out of the test set with the reason, instead of being scored with a made-up encoding
    assert row not in ss["X_test"].index and "wasn't in the training data" in ss["held_out_removed"]["Test"][row]


def test_preparing_never_changes_the_raw_test_rows() -> None:
    at = new_app(titanic_like())
    split(at, "Survived")
    ss = at.session_state
    before = ss["split"]["data"].copy()
    fill_missing(at, ["Age"], "Fill with Median")
    scale(at, ["Fare"], "MinMax Scaling")
    pd.testing.assert_frame_equal(ss["split"]["data"], before)


# ---- Which rows go where -------------------------------------------------------------------------------------------

def test_no_row_and_no_copy_is_in_two_sets() -> None:
    # 50 records saved twice, each entry with its own ID: the copies only differ in the ID
    data = titanic_like()
    data = pd.concat([data, data.iloc[:50]], ignore_index=True)
    data["PassengerId"] = np.arange(len(data))
    for remove_repeats in (True, False):
        settings = dict(app_split_settings(data, "Survived"), sets="Train, Validation, and Test", train_size=0.6,
                        val_size=0.2, test_size=0.2, remove_repeats=remove_repeats)
        split_state, left_out = make_split(data, settings, 0)
        sets = [split_state[k] for k in ("train_index", "val_index", "test_index")]
        assert sum(len(s) for s in sets) == len(pd.Index([]).append(sets).unique())        # no row twice
        keys = row_keys(split_state["data"], settings["ignored_columns"])
        groups = [set(keys[s]) for s in sets]
        assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])  # no copy in two sets
        assert left_out.repeats == (50 if remove_repeats else 0)


def test_rows_without_a_target_are_in_no_set() -> None:
    data = titanic_like()
    data.loc[:9, "Survived"] = np.nan
    at = new_app(data)
    split(at, "Survived")
    ss = at.session_state
    used = ss["split"]["train_index"].append(ss["split"]["test_index"])
    assert not used.isin(range(10)).any() and len(ss["X_train"]) + len(ss["X_test"]) <= len(data) - 10


def test_splitting_again_starts_the_preparation_over() -> None:
    # The steps learned from the old training rows; they would be wrong for new training rows
    at = new_app(titanic_like())
    split(at, "Survived")
    ss = at.session_state
    fill_missing(at, ["Age"], "Fill with Median")
    assert not ss["df"]["Age"].isna().any()
    # Shown in the same run as the step, before the next click (which could be Split Data itself)
    assert any("starts the preparation over: the 1 step applied" in w.value for w in at.warning)
    button(at, "Split Data").click().run()
    assert len(ss["recipe"]) == ss["split"]["steps_at_split"] and ss["df"]["Age"].isna().any()


# ---- Cross-validation --------------------------------------------------------------------------------------------

def test_cross_validation_keeps_copies_in_one_part(monkeypatch: pytest.MonkeyPatch) -> None:
    # Every row is there 3 times. If copies were in different parts, a part would be scored on rows the model trained on
    rng = np.random.default_rng(0)
    base = pd.DataFrame({"a": rng.normal(size=40), "b": rng.normal(size=40)})
    X = pd.concat([base] * 3, ignore_index=True)
    y = pd.Series((X["a"] > 0).astype(int), name="y")
    parts: list[tuple[np.ndarray, np.ndarray]] = []

    class RecordingSplitter(cv.StratifiedGroupKFold):
        def split(self, X: pd.DataFrame, y: np.ndarray | None = None, groups: np.ndarray | None = None):  # type: ignore[override]
            for train_rows, test_rows in super().split(X, y, groups):
                parts.append((train_rows, test_rows))
                yield train_rows, test_rows

    monkeypatch.setattr(cv, "StratifiedGroupKFold", RecordingSplitter)
    monkeypatch.setattr(cv, "best_config_estimator", lambda model: LogisticRegression())   # no FLAML search needed
    scores, folds = cv.run_cross_validation(None, X, y, "accuracy", "Classification", balanced=False)
    assert scores is not None and len(parts) == folds
    keys = row_keys(pd.concat([X, y], axis=1)).to_numpy()
    for train_rows, test_rows in parts:
        assert not set(keys[train_rows]) & set(keys[test_rows])


# ---- Problems only the test rows have ---------------------------------------------------------------------------

def test_gaps_only_in_the_test_rows_point_to_a_leak_free_fix() -> None:
    data = titanic_like().drop(columns=["Cabin"])
    data["Fare"] = data["Fare"].astype(float)
    test_rows = make_split(data, app_split_settings(data, "Survived"), 0)[0]["test_index"]
    data.loc[test_rows[:5], "Fare"] = np.nan
    at = new_app(data)
    split(at, "Survived")
    ss = at.session_state
    assert not ss["X_train"]["Fare"].isna().any() and ss["X_test"]["Fare"].isna().sum() == 5
    at.selectbox(key="problem_type").select("Classification").run()
    text = " ".join(w.value for w in at.warning)
    assert "Missing values in the test rows" in text and "learned from the training rows" in text
