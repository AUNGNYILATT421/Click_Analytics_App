"""
project_file.py
Save and open a project: the current data, the column information as loaded, the recorded preparation
steps and the split, so work can be continued later (Streamlit sessions are lost when the page is refreshed).

The file is a zip of plain data - tables as Parquet, everything else as JSON - read back with a whitelist.
Nothing in it can run code, unlike a pickle file, so opening a project from anyone is safe. The trained model
isn't included (a model can only be stored as a pickle): train again after opening.

Inside the zip:
  project.json        format, version, column information, recorded steps, and the split (settings, which rows
                      are in each set, steps_at_split) or null before splitting
  data.parquet        the current data: the prepared training rows after a split, otherwise all rows
  split_data.parquet  after a split only: every row as it was at the split (the raw validation/test rows are read
                      from it). The set of each row is stored as row labels, not worked out again when opening, so
                      a different pandas version (which might hash rows differently) can't move rows between sets.
Version 1 files (saved before the split-first order) have no split; they open as data that hasn't been split.
"""

import io
import json
import zipfile
import numpy as np
import pandas as pd
from typing import BinaryIO
from schemas import InputSchema, OpenedProject, RecipeStep, SplitSettings, SplitState
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler

FORMAT = "click-analytics-project"
VERSION = 2
READABLE_VERSIONS: tuple[int, ...] = (1, 2)
MAX_PROJECT_BYTES = 200 * 1024**2     # same limit as uploaded files
# Any value JSON can hold. The definition refers to itself: a list or dict can contain more JSON values.
type JsonValue = None | bool | int | float | str | list[JsonValue] | dict[str, JsonValue]

SCALERS: dict[str, type] = {"StandardScaler": StandardScaler, "MinMaxScaler": MinMaxScaler, "RobustScaler": RobustScaler}


class ProjectError(Exception):
    pass


def _encode(v: object) -> JsonValue:
    # JSON-safe, typed encoding of the values found in the recorded steps and the column information
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if v is None or isinstance(v, (str, int)):
        return v
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return {"$float": repr(float(v))} if not np.isfinite(v) else float(v)
    if isinstance(v, dict):
        return {"$dict": [[_encode(k), _encode(x)] for k, x in v.items()]}
    if isinstance(v, (list, tuple)):
        return {"$tuple" if isinstance(v, tuple) else "$list": [_encode(x) for x in v]}
    if isinstance(v, (set, frozenset)):
        return {"$set": [_encode(x) for x in sorted(v, key=str)]}
    if isinstance(v, np.ndarray):
        return {"$array": [_encode(x) for x in v.tolist()], "dtype": str(v.dtype)}
    if type(v).__name__ in SCALERS:
        fitted = {k: _encode(x) for k, x in vars(v).items() if k.endswith("_")}
        return {"$scaler": type(v).__name__, "params": _encode(v.get_params()), "fitted": fitted}
    if isinstance(v, pd.Timestamp):
        return {"$timestamp": v.isoformat()}
    try:
        return {"$dtype": str(pd.api.types.pandas_dtype(v))}
    except TypeError:
        raise ProjectError(f"a value of type {type(v).__name__} can't be saved")


def _decode(v: JsonValue) -> object:
    # The reverse of _encode; only the tags listed below are accepted (the whitelist)
    if not isinstance(v, dict):
        if isinstance(v, list):
            raise ProjectError("unexpected list")
        return v
    (tag, payload), = [(k, x) for k, x in v.items() if k.startswith("$")]
    if tag == "$float":
        return float(payload)
    if tag == "$dict":
        return {_decode(k): _decode(x) for k, x in payload}
    if tag == "$list":
        return [_decode(x) for x in payload]
    if tag == "$tuple":
        return tuple(_decode(x) for x in payload)
    if tag == "$set":
        return {_decode(x) for x in payload}
    if tag == "$array":
        return np.array([_decode(x) for x in payload], dtype=np.dtype(v["dtype"]))
    if tag == "$timestamp":
        return pd.Timestamp(payload)
    if tag == "$dtype":
        return pd.api.types.pandas_dtype(payload)
    if tag == "$scaler":
        if payload not in SCALERS:
            raise ProjectError(f"unknown scaler {payload}")
        scaler = SCALERS[payload](**_decode(v["params"]))
        for k, x in v["fitted"].items():
            if not k.endswith("_") or k.startswith("_"):
                raise ProjectError("unexpected scaler attribute")
            setattr(scaler, k, _decode(x))
        return scaler
    raise ProjectError(f"unknown value {tag}")


def _frame_bytes(df: pd.DataFrame) -> tuple[bytes, list[object]]:
    # Returns (the table as Parquet, its column names). Parquet needs text column names, so the columns are stored as
    # "0", "1", ... and the real names are kept in project.json. The row labels are kept too (they tell the rows apart)
    frame = df.copy()
    names = list(frame.columns)
    frame.columns = [str(i) for i in range(len(names))]
    out = io.BytesIO()
    frame.to_parquet(out, index=True)
    return out.getvalue(), names


def _read_frame(z: zipfile.ZipFile, name: str, column_names: JsonValue) -> pd.DataFrame:
    df = pd.read_parquet(io.BytesIO(z.read(name)))
    df.columns = _decode(column_names)
    return df


def _row_labels(index: pd.Index | None) -> JsonValue:
    return None if index is None else [int(i) for i in index]


def project_bytes(df: pd.DataFrame, input_schema: InputSchema, recipe: list[RecipeStep], split: SplitState | None = None) -> bytes:
    # Returns the .zip file's contents
    data, names = _frame_bytes(df)
    meta = {"format": FORMAT, "version": VERSION, "rows": len(df), "columns": len(df.columns),
            "input_schema": _encode(input_schema), "recipe": _encode(recipe), "column_names": _encode(names), "split": None}
    files = {"data.parquet": data}
    if split is not None:
        split_data, split_names = _frame_bytes(split["data"])
        files["split_data.parquet"] = split_data
        meta["split"] = {"settings": _encode(split["settings"]), "column_names": _encode(split_names),
                         "train_index": _row_labels(split["train_index"]), "val_index": _row_labels(split["val_index"]),
                         "test_index": _row_labels(split["test_index"]), "steps_at_split": split["steps_at_split"]}
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("project.json", json.dumps(meta))
        for name, contents in files.items():
            z.writestr(name, contents)
    return out.getvalue()


def _read_split(z: zipfile.ZipFile, saved: JsonValue, n_steps: int) -> SplitState:
    # saved: the "split" part of project.json; n_steps: the number of recorded steps
    # Checks everything before using it, so a damaged or hand-edited file gives a clear error instead of wrong sets
    if not isinstance(saved, dict) or "split_data.parquet" not in z.namelist():
        raise ProjectError("the split information is damaged")
    data = _read_frame(z, "split_data.parquet", saved["column_names"])
    settings = _decode(saved["settings"])
    if not isinstance(settings, dict) or not SplitSettings.__required_keys__ <= set(settings):
        raise ProjectError("the split settings are damaged")
    if settings["target"] not in data.columns:
        raise ProjectError("the target column is missing from the split data")

    def labels(key: str) -> pd.Index | None:
        rows = saved[key]
        if rows is None:
            return None
        if not isinstance(rows, list) or not all(isinstance(i, int) and not isinstance(i, bool) for i in rows):
            raise ProjectError("the split rows are damaged")
        index = pd.Index(rows, dtype="int64")
        if not index.isin(data.index).all():
            raise ProjectError("the split refers to rows that aren't in the data")
        return index

    train, val, test = labels("train_index"), labels("val_index"), labels("test_index")
    if train is None or test is None or (val is None) != (settings["sets"] == "Train and Test"):
        raise ProjectError("the split rows are damaged")
    # The sets must not share a row: that is the whole point of the split
    together = train.append([i for i in (val, test) if i is not None])
    if together.has_duplicates:
        raise ProjectError("a row is in more than one set")
    steps_at_split = saved["steps_at_split"]
    if not isinstance(steps_at_split, int) or not 0 <= steps_at_split <= n_steps:
        raise ProjectError("the split information is damaged")
    return {"settings": settings, "data": data, "train_index": train, "val_index": val, "test_index": test,
            "steps_at_split": steps_at_split}


def load_project(file: str | BinaryIO) -> OpenedProject:
    # file: a path, or a file uploaded in the app
    # Raises ProjectError with a plain-language reason
    try:
        z = zipfile.ZipFile(file)
    except zipfile.BadZipFile:
        raise ProjectError("this isn't a Click Analytics project file")
    with z:
        names = set(z.namelist())
        if not {"project.json", "data.parquet"} <= names:
            raise ProjectError("this isn't a Click Analytics project file")
        # Check the unpacked sizes before reading, so a small file can't expand to fill the memory
        if sum(z.getinfo(n).file_size for n in names) > MAX_PROJECT_BYTES:
            raise ProjectError("the project is too large to open")
        try:
            meta = json.loads(z.read("project.json"))
        except ValueError:
            raise ProjectError("the project information is damaged")
        if meta.get("format") != FORMAT:
            raise ProjectError("this isn't a Click Analytics project file")
        if meta.get("version") not in READABLE_VERSIONS:
            raise ProjectError("this project was saved by a different version of the app")
        try:
            df = _read_frame(z, "data.parquet", meta["column_names"])
            recipe = _decode(meta["recipe"])
            split = _read_split(z, meta["split"], len(recipe)) if meta.get("split") is not None else None
            return OpenedProject(df, _decode(meta["input_schema"]), recipe, split)
        except (ProjectError, KeyError, TypeError, ValueError) as e:
            raise ProjectError(f"the project information is damaged ({e})")
