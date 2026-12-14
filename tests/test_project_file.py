# Save and open a project: the data, the recorded steps and the split come back exactly, and bad files are refused safely
import io
import json
import zipfile

import numpy as np
import pandas as pd
import pytest

from conftest import new_app, prepare_titanic, split, titanic_like
from project_file import ProjectError, load_project, project_bytes
from recipe import prepare_rows
from prediction import build_rows
from schemas import InputSchema, RecipeStep, SplitState

# The prepared project (fixture prepared): raw data, prepared training rows, input schema, recipe, split
PreparedProject = tuple[pd.DataFrame, pd.DataFrame, InputSchema, list[RecipeStep], SplitState]


@pytest.fixture(scope="module")
def prepared() -> PreparedProject:
    raw = titanic_like()
    at = new_app(raw)
    split(at, "Survived")
    prepare_titanic(at)
    ss = at.session_state
    return raw, ss["df"], ss["input_schema"], ss["recipe"], ss["split"]


def test_project_round_trip(prepared: PreparedProject) -> None:
    raw, df, schema, recipe, split_state = prepared
    df2, schema2, recipe2, split2 = load_project(io.BytesIO(project_bytes(df, schema, recipe, split_state)))
    pd.testing.assert_frame_equal(df2, df)      # row labels included
    assert schema2 == schema
    # The split comes back exactly: the same rows in each set, the same settings, the same raw data
    pd.testing.assert_frame_equal(split2["data"], split_state["data"])
    for key in ("train_index", "test_index"):
        assert split2[key].equals(split_state[key])
    assert split2["val_index"] is None and split2["settings"] == split_state["settings"]
    assert split2["steps_at_split"] == split_state["steps_at_split"]
    assert [s["label"] for s in recipe2] == [s["label"] for s in recipe]
    # The reopened steps prepare new rows exactly like the original ones (including the fitted scaler)
    needed = ["Pclass", "Sex", "Age", "SibSp", "Parch", "Fare", "Embarked"]
    rows = raw.loc[raw[needed].notna().all(axis=1), needed]
    cols = [c for c in df.columns if c != "Survived"]
    a = prepare_rows(build_rows(rows, needed, schema, recipe)[0], recipe, cols)[0]
    b = prepare_rows(build_rows(rows, needed, schema2, recipe2)[0], recipe2, cols)[0]
    assert np.array_equal(a.astype(float).values, b.astype(float).values)


def test_opened_project_continues_in_the_app(prepared: PreparedProject) -> None:
    raw, df, schema, recipe, split_state = prepared
    project = load_project(io.BytesIO(project_bytes(df, schema, recipe, split_state)))
    at = new_app()
    ss = at.session_state
    ss["df"], ss["input_schema"], ss["recipe"], ss["split"] = project.df, project.input_schema, project.recipe, project.split
    at.run()
    assert not at.exception and len(ss["recipe"]) == len(recipe)
    # The split is ready again: the sets are rebuilt from it, so training can start without splitting again
    assert len(ss["X_train"]) == len(df) and len(ss["X_test"]) + len(ss["held_out_removed"].get("Test", {})) == len(split_state["test_index"])


def make_zip(files: dict[str, bytes | str]) -> io.BytesIO:
    # files: name inside the zip -> its contents
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as z:
        for name, data in files.items():
            z.writestr(name, data)
    out.seek(0)
    return out


def test_bad_files_are_refused(prepared: PreparedProject) -> None:
    raw, df, schema, recipe, split_state = prepared
    good = zipfile.ZipFile(io.BytesIO(project_bytes(df, schema, recipe, split_state)))
    meta, data, split_data = json.loads(good.read("project.json")), good.read("data.parquet"), good.read("split_data.parquet")
    with pytest.raises(ProjectError, match="isn't a Click Analytics project"):
        load_project(io.BytesIO(b"not a zip"))
    with pytest.raises(ProjectError, match="isn't a Click Analytics project"):
        load_project(make_zip({"model.pkl": b"anything"}))
    with pytest.raises(ProjectError, match="different version"):
        load_project(make_zip({"project.json": json.dumps(dict(meta, version=99)), "data.parquet": data}))
    # Only whitelisted values can be rebuilt: an unknown object type is refused instead of being created
    evil = json.dumps(meta).replace('"$scaler": "MinMaxScaler"', '"$scaler": "os.system"')
    with pytest.raises(ProjectError, match="damaged"):
        load_project(make_zip({"project.json": evil, "data.parquet": data}))
    # A row in both the training and the test set is refused: that would undo the point of the split
    leaky = dict(meta, split=dict(meta["split"], test_index=meta["split"]["test_index"] + meta["split"]["train_index"][:1]))
    with pytest.raises(ProjectError, match="more than one set"):
        load_project(make_zip({"project.json": json.dumps(leaky), "data.parquet": data, "split_data.parquet": split_data}))
