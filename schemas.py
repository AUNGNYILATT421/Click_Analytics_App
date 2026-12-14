"""
schemas.py
The shapes of the structured values shared between several of the app's files, in one place.
(Shapes used inside a single file are defined in that file, next to the code that uses them.)
Type hints elsewhere refer to these names, e.g. build_input_schema(...) -> InputSchema.

TypedDict:  a normal dict, with the keys it must have and the type of each value written down.
            Python doesn't check it while running; it documents the shape and lets VS Code warn about typos in keys.
NamedTuple: a tuple whose parts also have names. It still unpacks like a tuple, but settings.metric is clearer
            than settings[1].
"""

from typing import Literal, NamedTuple, NotRequired, TypedDict

import pandas as pd
from flaml import AutoML
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler


# ---- Recipe steps -------------------------------------------------------------------------------------------
# Every change to the data is recorded as one step (recipe.record_step), so new rows can be prepared the same way
# before prediction (recipe.apply_step). Steps are also saved in project files and model downloads.
# Every step has "op" (what was done) and "label" (the text shown in Steps Applied). The other keys depend on "op";
# kinds of step that keep exactly the same information share one TypedDict.

class TrainingOnlyStep(TypedDict):
    # "rows" = rows deleted by hand, or duplicate rows removed: a choice about particular training rows,
    # so it is never replayed (not on the validation/test rows, not on new rows)
    op: Literal["rows"]
    label: str

class ColumnsStep(TypedDict):
    # "drop_columns" = these columns removed; "select_columns" = only these columns kept;
    # "blank_to_missing" = empty or space-only text in these columns turned into missing values;
    # "drop_missing" = rows with a missing value in any of these columns removed;
    # "ffill_bfill" = missing values in these columns filled from the neighbouring rows of the same set.
    # "drop_missing" and "ffill_bfill" are rules about whole sets of rows: they are replayed on the validation/test
    # rows (recipe.prepare_held_out) but not on new rows for prediction
    op: Literal["drop_columns", "select_columns", "blank_to_missing", "drop_missing", "ffill_bfill"]
    columns: list[str]
    label: str

class ConvertStep(TypedDict):
    op: Literal["convert"]
    columns: list[str]
    to: Literal["Integer", "Float", "Text", "Boolean", "Datetime"]
    label: str

class FillStep(TypedDict):
    op: Literal["fill"]
    values: dict[str, object]   # column -> the value its gaps were filled with (a mean, median or most common value)
    label: str

class MappingStep(TypedDict):
    # Categories replaced by numbers: "ordinal" = {category: 0, 1, 2, ...}; "count_frequency" = {category: share of the rows}
    op: Literal["ordinal", "count_frequency"]
    mappings: dict[str, dict[object, float]]        # column -> {category: number}
    label: str

class OneHotStep(TypedDict):
    op: Literal["one_hot"]
    # column -> (its categories, [(new 0/1 column, the category it stands for)]); the first category has no column
    columns: dict[str, tuple[set[str], list[tuple[str, str]]]]
    label: str

class ScaleStep(TypedDict):
    op: Literal["scale"]
    columns: list[str]
    scaler: StandardScaler | MinMaxScaler | RobustScaler   # fitted on the training data, reused on new rows
    label: str

class TransformStep(TypedDict):
    op: Literal["transform"]
    method: Literal["Log Transformation", "Square Root Transformation", "Cube Root Transformation", "Exponential Transformation"]
    columns: list[str]
    label: str

class ConstantStep(TypedDict):
    # A number added to, subtracted from, multiplied with, or divided into the columns
    op: Literal["constant"]
    columns: list[str]
    sign: Literal["+", "-", "*", "/"]
    value: float
    label: str

class ExtractStep(TypedDict):
    # A new column made from two others: name = a (sign) b
    op: Literal["extract"]
    name: str
    a: str
    b: str
    sign: Literal["+", "-", "*", "/"]
    label: str

# "Any one of these": a step is exactly one of the kinds above, told apart by its "op"
RecipeStep = (TrainingOnlyStep | ColumnsStep | ConvertStep | FillStep | MappingStep | OneHotStep
              | ScaleStep | TransformStep | ConstantStep | ExtractStep)


# ---- Input schema: the columns of the data as it was loaded (recipe.build_input_schema) --------------------------
# Used to build the prediction form (one field per column) and to check uploaded files of new rows.

ColumnKind = Literal["bool", "int", "float", "category"]

class ColumnInfo(TypedDict):
    kind: ColumnKind
    options: NotRequired[list[object]]   # the allowed values: for "bool" and "category" columns only
    dtype: NotRequired[object]           # the pandas dtype of a "category" column, so new values get the same type
    non_negative: NotRequired[bool]      # True when the loaded data had no negative numbers (not set for "bool")

InputSchema = dict[str, ColumnInfo]      # column name -> what kind of value it takes


# ---- Data splitting (data_splitting.py) -------------------------------------------------------------------------
# The data is split BEFORE it is prepared, so no preparation step can learn anything from the validation or test rows.
# After the split, st.session_state.df holds the training rows only; every preparation section changes those and records
# a recipe step with the values it learned from them. The validation and test rows are kept raw (as they were at the
# split) and are prepared only by replaying those recorded steps, the same way new rows are prepared for prediction.

SplitSets = Literal["Train and Test", "Train, Validation, and Test"]

class SplitSettings(TypedDict):
    # What the user chose when splitting. Saved in project files, so reopening a project makes exactly the same split
    target: str             # the column the model will predict
    sets: SplitSets
    train_size: float       # share of the rows, e.g. 0.7
    val_size: float         # 0.0 when there is no validation set
    test_size: float
    seed: int               # random_state for train_test_split: the same seed puts the same rows in each set every time
    ignored_columns: list[str]  # ID columns left out when comparing rows (data_check.identifier_columns)
    remove_repeats: bool    # True = rows that repeat another row (apart from the ID columns) were removed before splitting.
                            # Either way, rows that look the same always go into the same set (a grouped split)

class SplitState(TypedDict):
    # Stored as st.session_state['split'] once the data has been split (None before that)
    settings: SplitSettings
    data: pd.DataFrame              # every row as it was at the split, target included; never changed. Splitting again
                                    # starts over from it, and the validation/test rows are read from it
    train_index: pd.Index           # which rows of `data` are in each set
    val_index: pd.Index | None      # None for 2 sets
    test_index: pd.Index
    steps_at_split: int             # len(recipe) at the split: the steps after this many were learned from the
                                    # training rows only, so they are the ones replayed on the validation/test rows


# ---- Project files (project_file.py, opened in app.py) ----------------------------------------------------------

class OpenedProject(NamedTuple):
    # What project_file.load_project reads back from a saved project
    df: pd.DataFrame                # the current data: the prepared training rows if the project was split, else all rows
    input_schema: InputSchema       # the columns of the data as it was first loaded
    recipe: list[RecipeStep]        # every recorded step
    split: SplitState | None        # the split, exactly as it was; None if the project was saved before splitting


# ---- Training (model_building.py), also used by evaluation and prediction --------------------------------------

ProblemType = Literal["Classification", "Regression"]

# The trained model: FLAML's AutoML search result, or a scikit-learn Pipeline whose last step is that AutoML
# (when Fill Missing Values or Scale Features was chosen at training time, model_building.add_training_preprocessing)
TrainedModel = AutoML | Pipeline


class TrainedSettings(NamedTuple):
    # What the model was optimised for: written by model_building, read by cross_validation
    metric_label: str           # the name shown to users, e.g. "F1 Score"
    metric: str                 # FLAML's name for it, e.g. "macro_f1"
    problem_type: ProblemType
    balanced: bool              # True when rare classes were given more weight in training


class ModelBundle(TypedDict):
    # The "Download Model" file: the model plus everything needed to prepare raw new rows (model_building.model_bundle)
    format: Literal["click-analytics-model"]   # marks the file as ours (predict_with_bundle.py checks it)
    version: int                    # the bundle layout's version, so a future layout can still read old files
    model: TrainedModel
    problem_type: ProblemType | None
    target: str | None              # the column the model predicts
    model_columns: list[str]        # the features the model was trained on, in order
    input_schema: InputSchema       # the columns of the data as it was loaded
    recipe: list[RecipeStep]        # every preparation step, replayed on new rows
    needed_inputs: list[str]        # the original columns a new row must have
    packages: NotRequired[dict[str, str]]   # package -> version used; added only when the file is written (model_bytes)
