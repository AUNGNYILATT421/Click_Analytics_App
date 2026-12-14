"""
recipe.py
Records every change applied to the data (and the values learned from it), so other rows can be prepared
exactly the same way: the validation and test rows (prepare_held_out) and new rows for prediction (prepare_rows).
Nothing is re-learned from those rows.
"""

import numpy as np
import pandas as pd
import streamlit as st
from collections.abc import Callable, Iterable, Sequence
from schemas import ColumnKind, InputSchema, RecipeStep


def build_input_schema(df: pd.DataFrame) -> InputSchema:
    # The columns of the data as it was loaded, and what kind of value each one takes (used for the prediction form)
    schema: InputSchema = {}
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_bool_dtype(s):
            schema[col] = {"kind": "bool", "options": [True, False]}
        elif pd.api.types.is_integer_dtype(s):
            schema[col] = {"kind": "int"}
        elif pd.api.types.is_numeric_dtype(s):
            schema[col] = {"kind": "float"}
        else:
            values = [v for v in s.dropna().unique() if not (isinstance(v, str) and v.strip() == "")]
            schema[col] = {"kind": "category", "options": sorted(values, key=str), "dtype": s.dtype}
        # New values may not be negative when the loaded data had none (e.g. tenure, charges, age)
        if not pd.api.types.is_bool_dtype(s):
            num = pd.to_numeric(s, errors='coerce').dropna()
            schema[col]["non_negative"] = bool(len(num)) and bool((num >= 0).all())
    return schema


def input_kind(col: str, schema: InputSchema, recipe: Sequence[RecipeStep]) -> ColumnKind:
    # The kind of value to ask for: a column stored as text but converted to numbers before training
    # (e.g. Telco's TotalCharges, which has blank values) is entered as a number, then converted the same way
    for step in recipe:
        if step["op"] == "convert" and col in step["columns"]:
            return {"Integer": "int", "Float": "float"}.get(step["to"], schema[col]["kind"])
    return schema[col]["kind"]


# Steps that remove or fill rows using the other rows of the same set. New rows for prediction skip them:
# a row is predicted on its own, so there are no other rows to fill it from, and dropping it would only hide it
ROW_STEPS: tuple[str, ...] = ("rows", "drop_missing", "ffill_bfill")


def blank_mask(s: pd.Series) -> pd.Series:
    # Returns a True/False Series with the same rows as s
    # True for text values that are empty or contain only spaces
    if not (pd.api.types.is_object_dtype(s.dtype) or pd.api.types.is_string_dtype(s.dtype)):
        return pd.Series(False, index=s.index)
    return s.apply(lambda v: isinstance(v, str) and v.strip() == "")


def record_step(step: RecipeStep) -> None:
    # Called by every operation that changes the data, right after it is applied
    st.session_state.setdefault('recipe', []).append(step)


def required_inputs(recipe: list[RecipeStep], original_columns: list[str], model_columns: list[str]) -> list[str]:
    # The original columns a new row needs: those the model's features are built from (directly or through other steps)
    sources = feature_sources(recipe, original_columns)
    needed = set().union(*(sources.get(col, set()) for col in model_columns))
    return [col for col in original_columns if col in needed]


def feature_sources(recipe: list[RecipeStep], original_columns: list[str]) -> dict[str, set[str]]:
    # For every column at the end of the recorded steps: the original columns it is built from
    deps = {col: {col} for col in original_columns}
    for step in recipe:
        op = step["op"]
        if op == "drop_columns":
            for col in step["columns"]:
                deps.pop(col, None)
        elif op == "select_columns":
            deps = {col: deps.get(col, set()) for col in step["columns"]}
        elif op == "one_hot":
            for col, (_, dummies) in step["columns"].items():
                source = deps.pop(col, set())
                for dummy, _ in dummies:
                    deps[dummy] = source
        elif op == "extract":
            deps[step["name"]] = deps.get(step["a"], set()) | deps.get(step["b"], set())
    return deps


def target_steps(recipe: list[RecipeStep], target: str) -> list[str]:
    # Returns the labels of those steps
    # Recorded steps that changed the target column itself (its predictions are then on that changed scale)
    changing = ("convert", "ordinal", "count_frequency", "scale", "transform", "constant")
    return [step["label"] for step in recipe
            if step["op"] in changing and target in (step.get("columns") or step.get("mappings") or [])]


class StepProblem(Exception):
    pass


def _present(rows: pd.DataFrame, cols: Iterable[str]) -> list[str]:
    # The columns of cols that rows actually has (cols can be a list, or a dict whose keys are column names)
    return [c for c in cols if c in rows.columns]


def _drop_bad(rows: pd.DataFrame, bad: pd.Series, message: Callable[[int], str], problems: dict[int, str]) -> pd.DataFrame:
    # bad: True/False per row; message: builds the explanation for one row index; problems is filled in place
    # Remove rows that can't be prepared, remembering why (the first problem of each row is kept)
    for i in rows.index[bad]:
        problems.setdefault(i, message(i))
    return rows[~bad]


def _convert_rows(s: pd.Series, to: str) -> tuple[pd.Series, pd.Series]:
    # Vectorised version of eda_module.convert_column: returns (converted values, mask of rows that can't be converted)
    if to in ("Integer", "Float"):
        num = pd.to_numeric(s, errors='coerce')
        bad = num.isna() | (num % 1 != 0) if to == "Integer" else num.isna() & s.notna()
        return (num.where(~bad, 0).astype("int64") if to == "Integer" else num.astype(float)), bad
    if to == "Text":
        return s.astype(object).where(s.isna(), s.astype(str)), pd.Series(False, index=s.index)
    if to == "Boolean":
        mapping = {"true": True, "false": False, "yes": True, "no": False, "1": True, "0": False, "1.0": True, "0.0": False}
        mapped = s.astype(str).str.strip().str.lower().map(mapping)
        return mapped.fillna(False).astype(bool), mapped.isna()
    if to == "Datetime":
        dates = pd.to_datetime(s, errors='coerce', format='mixed')
        return dates, dates.isna()
    raise StepProblem(f"Unknown conversion: {to}")


def apply_step(rows: pd.DataFrame, step: RecipeStep, problems: dict[int, str]) -> pd.DataFrame:
    # Apply one recorded step to new rows, with the values learned from the training data.
    # Rows that can't be prepared are removed and their reason is stored in `problems` (row index -> message).
    op = step["op"]
    if op in ROW_STEPS or op == "blank_to_missing":
        return rows     # row cleaning isn't applied to new rows (see ROW_STEPS); complete new rows have no blanks to fill
    if op == "drop_columns":
        return rows.drop(columns=_present(rows, step["columns"]))
    if op == "select_columns":
        return rows[_present(rows, step["columns"])]
    if op == "convert":
        for col in _present(rows, step["columns"]):
            original = rows[col]
            result, bad = _convert_rows(original, step["to"])
            rows = rows.assign(**{col: result})
            rows = _drop_bad(rows, bad, lambda i, c=col, v=original: f"**`{c}`** = `{v[i]}` can't be converted to {step['to']}.", problems)
        return rows
    if op == "fill":
        values = {col: v for col, v in step["values"].items() if col in rows.columns}
        return rows.fillna(values)
    if op in ("ordinal", "count_frequency"):
        for col in _present(rows, step["mappings"]):
            mapping, s = step["mappings"][col], rows[col]
            bad = ~s.isin(list(mapping))
            rows = _drop_bad(rows, bad, lambda i, c=col, v=s: f"**`{c}`** = `{v[i]}` wasn't in the training data, so the model can't use it.", problems)
            rows = rows.assign(**{col: rows[col].map(mapping).astype(float)})
        return rows
    if op == "one_hot":
        new_columns = {}
        for col in _present(rows, step["columns"]):
            categories, dummies = step["columns"][col]
            values = rows[col].astype(str)
            bad = ~values.isin(categories)
            rows = _drop_bad(rows, bad, lambda i, c=col, v=values: f"**`{c}`** = `{v[i]}` wasn't in the training data, so the model can't use it.", problems)
            values = values[rows.index]
            for dummy, category in dummies:
                new_columns[dummy] = values == category
        rows = rows.drop(columns=_present(rows, step["columns"]))
        return pd.concat([rows, pd.DataFrame({k: v[rows.index] for k, v in new_columns.items()}, index=rows.index)], axis=1)
    if op == "scale":
        cols = step["columns"]
        if not _present(rows, cols) or rows.empty:
            return rows
        # The scaler was fitted on all these columns; columns the model doesn't need are filled with 0 and discarded
        frame = pd.DataFrame({c: rows[c] if c in rows.columns else 0.0 for c in cols}, index=rows.index)
        scaled = step["scaler"].transform(frame)
        for i, c in enumerate(cols):
            if c in rows.columns:
                rows[c] = scaled[:, i]
        return rows
    if op == "transform":
        cols = _present(rows, step["columns"])
        x = rows[cols].astype(float)
        rows[cols] = {"Log Transformation": np.log1p, "Square Root Transformation": lambda v: np.sign(v) * np.sqrt(np.abs(v)),
                      "Cube Root Transformation": np.cbrt, "Exponential Transformation": np.exp}[step["method"]](x)
        return rows
    if op == "constant":
        cols = _present(rows, step["columns"])
        v = step["value"]
        rows[cols] = {"+": rows[cols] + v, "-": rows[cols] - v, "*": rows[cols] * v, "/": rows[cols] / v}[step["sign"]]
        return rows
    if op == "extract":
        if step["a"] in rows.columns and step["b"] in rows.columns:
            a, b = rows[step["a"]], rows[step["b"]]
            rows[step["name"]] = {"+": a + b, "-": a - b, "*": a * b, "/": a / b}[step["sign"]]
        return rows
    raise StepProblem(f"Unknown step: {op}")


def prepare_held_out(raw: pd.DataFrame, steps: Sequence[RecipeStep]) -> tuple[pd.DataFrame, dict[int, str]]:
    # raw: validation or test rows as they were at the split (target included)
    # steps: the recipe steps recorded after the split, i.e. recipe[split['steps_at_split']:]
    # Returns (the prepared rows, target included; {row index: why that row was removed})
    # Prepares the rows with the values each step learned from the TRAINING rows. Nothing is learned from these rows,
    # so the validation and test scores show how the model does on data it has never seen, like new data after release.
    rows = raw.copy()   # some steps change their rows in place; the stored raw rows must stay raw, because they are
                        # prepared again from the start after every new step or undo
    problems: dict[int, str] = {}
    for step in steps:
        op = step["op"]
        if op == "blank_to_missing":
            # The same rule as on the training rows (missing_values_handler); new rows for prediction skip it
            for col in _present(rows, step["columns"]):
                rows.loc[blank_mask(rows[col]), col] = np.nan
        elif op == "drop_missing":
            # The same rule as on the training rows: a fixed rule, so nothing is learned from these rows
            cols = _present(rows, step["columns"])
            missing = rows[cols].isna()
            rows = _drop_bad(rows, missing.any(axis=1),
                             lambda i, m=missing: f"Missing value in {[str(c) for c in m.columns[m.loc[i]]]}; "
                                                  "rows like this were dropped from the training data too.", problems)
        elif op == "ffill_bfill":
            # Filled from neighbouring rows of the SAME set, never from training rows
            cols = _present(rows, step["columns"])
            rows[cols] = rows[cols].ffill().bfill()
        else:
            rows = apply_step(rows, step, problems)    # every other step works the same way as for new rows
    return rows, problems


def prepare_rows(rows: pd.DataFrame, recipe: list[RecipeStep], model_columns: list[str]
                 ) -> tuple[pd.DataFrame | None, dict[int, str], str | None]:
    # Replay every recorded step in order on many rows at once.
    # Returns (features for the rows that could be prepared, {row index: problem}, problem for all rows or None)
    problems: dict[int, str] = {}
    try:
        for step in recipe:
            rows = apply_step(rows, step, problems)
        missing = [c for c in model_columns if c not in rows.columns]
        if missing:
            return None, problems, f"These model features couldn't be built from the inputs: {missing}."
        prepared = rows[list(model_columns)]
        prepared.columns = pd.Index(list(prepared.columns), dtype=object)   # same as the split data (see data_splitting.py)
        return prepared, problems, None
    except StepProblem as e:
        return None, problems, str(e)


def prepare_row(row: pd.DataFrame, recipe: list[RecipeStep], model_columns: list[str]) -> tuple[pd.DataFrame | None, str | None]:
    # row: a DataFrame holding one row
    # One row: returns (features for the model, problem message or None)
    prepared, problems, problem = prepare_rows(row, recipe, model_columns)
    if problem or problems:
        return None, problem or next(iter(problems.values()))
    return prepared, None
