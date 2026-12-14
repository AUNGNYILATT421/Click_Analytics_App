# Undo, the data check, the near-leak and imbalance warnings, and the workflow guide (no model training needed)
import numpy as np
import pandas as pd
from sklearn.datasets import load_breast_cancer
from streamlit.testing.v1 import AppTest

from conftest import button, checkbox, delete_columns, errors, new_app, split, titanic_like


def sidebar_text(at: AppTest) -> str:
    return " ".join(m.value for m in at.sidebar.markdown) + " " + " ".join(c.value for c in at.sidebar.caption)


def can_undo(at: AppTest) -> bool:
    return any(b.key == "undo_last_step" for b in at.sidebar.button)


def test_undo_restores_the_data_and_steps() -> None:
    at = new_app(titanic_like())
    split(at, "Survived")
    train_rows = at.session_state["df"].copy()
    delete_columns(at, ["PassengerId", "Name"])
    checkbox(at, "Delete Rows").check().run()
    # The training rows keep their original row labels (shuffled by the split), so delete three that are in them
    at.text_input(key="rows_to_delete").input(", ".join(map(str, train_rows.index[:3]))).run()
    at.button(key="delete_rows_apply").click().run()     # changes the data in place
    assert len(at.session_state["recipe"]) == 2 and "Deleted columns" in sidebar_text(at)
    at.button(key="undo_last_step").click().run()
    assert len(at.session_state["df"]) == len(train_rows) and len(at.session_state["recipe"]) == 1
    at.button(key="undo_last_step").click().run()
    assert at.session_state["df"].equals(train_rows) and at.session_state["recipe"] == [] and not can_undo(at)


def test_at_most_five_steps_can_be_undone() -> None:
    at = new_app(titanic_like())
    split(at, "Survived")
    for col in ["PassengerId", "Name", "Cabin", "SibSp", "Parch", "Fare", "Embarked"]:
        delete_columns(at, [col])
    undone = 0
    while can_undo(at) and undone < 10:
        at.button(key="undo_last_step").click().run()
        undone += 1
    assert undone == 5 and len(at.session_state["recipe"]) == 2


def test_steps_after_the_split_reach_the_test_rows_and_undo_stops_at_the_split() -> None:
    at = new_app(load_breast_cancer(as_frame=True).frame)
    split(at, "target")
    delete_columns(at, ["mean radius"])
    assert at.session_state["X_train"] is not None
    at.button(key="undo_last_step").click().run()
    assert not can_undo(at)     # undo stops at the split: the copies from before it held the test rows too
    delete_columns(at, ["mean texture"])
    assert "mean texture" not in at.session_state["X_test"].columns     # replayed on the test rows
    at.button(key="undo_last_step").click().run()
    assert "mean texture" in at.session_state["X_test"].columns
    assert len(at.session_state["X_train"]) == len(at.session_state["df"])  # df holds the training rows only


def test_data_check_names_common_problems() -> None:
    at = new_app(titanic_like())
    text = " ".join(w.value for w in at.warning)
    assert "Identifier columns" in text and "PassengerId" in text and "Name" in text
    assert "Mostly empty columns" in text and "Cabin" in text
    clean = new_app(load_breast_cancer(as_frame=True).frame)
    assert any("No common problems" in s.value for s in clean.success)


def test_near_leak_is_a_warning_only() -> None:
    data = load_breast_cancer(as_frame=True).frame
    data["score"] = data["target"] * 0.97 + np.random.default_rng(1).normal(0, 0.05, len(data))
    at = new_app(data)
    at.selectbox(key="target").select("target").run()
    assert any("score" in w.value and "correlated" in w.value for w in at.warning)
    assert "score" in at.session_state["df"].columns


def test_imbalanced_classes_are_flagged() -> None:
    data = load_breast_cancer(as_frame=True).frame
    data = pd.concat([data[data.target == 1], data[data.target == 0].head(30)]).reset_index(drop=True)
    at = new_app(data)
    split(at, "target")
    at.selectbox(key="problem_type").select("Classification").run()
    assert any("Imbalanced classes" in i.value for i in at.info)
    assert any(c.key == "balance_classes" for c in at.checkbox)


def test_workflow_guide_follows_the_data() -> None:
    at = new_app(titanic_like())
    guide = [m.value for m in at.sidebar.markdown if m.value.startswith("1. ")][0].split("\n")
    assert "✓ Load data" in guide[0] and "○ Split the data" in guide[2]
    assert any("split the data" in i.value for i in at.sidebar.info)
    split(at, "Survived")
    guide = [m.value for m in at.sidebar.markdown if m.value.startswith("1. ")][0].split("\n")
    assert "✓ Split the data" in guide[2] and "○ Handle missing values" in guide[4]
    assert any("handle missing values" in i.value for i in at.sidebar.info)
    assert not errors(at)
