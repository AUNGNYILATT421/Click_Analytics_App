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

from flaml import AutoML
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler


# ---- Recipe steps -------------------------------------------------------------------------------------------
# Every change to the data is recorded as one step (recipe.record_step), so new rows can be prepared the same way
# before prediction (recipe.apply_step). Steps are also saved in project files and model downloads.
# Every step has "op" (what was done) and "label" (the text shown in Steps Applied). The other keys depend on "op";
# kinds of step that keep exactly the same information share one TypedDict.

class TrainingOnlyStep(TypedDict):
    # Changes to the training rows only, with nothing to replay on new rows:
    # "rows" = rows deleted, duplicates removed, or rows with missing values dropped;
    # "ffill_bfill" = missing values filled from neighbouring rows
    op: Literal["rows", "ffill_bfill"]
    label: str

class ColumnsStep(TypedDict):
    # "drop_columns" = these columns removed; "select_columns" = only these columns kept;
    # "blank_to_missing" = empty or space-only text in these columns turned into missing values
    op: Literal["drop_columns", "select_columns", "blank_to_missing"]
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
