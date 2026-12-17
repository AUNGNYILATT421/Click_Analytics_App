"""
schemas.py
The shapes of the structured values shared between several of the app's files, in one place.
(Shapes used inside a single file are defined in that file, next to the code that uses them.)
Type hints elsewhere refer to these names, e.g. build_input_schema(...) -> InputSchema.

TypedDict:  a normal dict, with the keys it must have and the type of each value written down.
            Python doesn't check it while running; it documents the shape and lets VS Code warn about typos in keys.
NamedTuple: a tuple whose parts also have names: part.X instead of part[0].
dataclass:  a class that only holds values, written as a list of fields. Used for the few objects kept in
            st.session_state (session_state.py).
"""

from dataclasses import dataclass, field
from typing import Literal, NamedTuple, NotRequired, TypedDict

import numpy as np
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


# ---- The loaded data (recipe.py, undo.py) --------------------------------------------------------------------------

class UndoSnapshot(TypedDict):
    # One kept copy of the data in the undo history
    steps: int                  # how many recipe steps had been applied when the copy was made
    df: pd.DataFrame | None     # the copy of the data; None when the data was too large to copy
    recipe: list[RecipeStep]    # the recipe at that moment, so Undo restores the steps list too
    bytes: int                  # memory used by the copy, for the 200 MB history budget

@dataclass(eq=False)     # eq=False: two objects are equal only if they are the same one (DataFrames can't be compared with ==)
class WorkingData:
    # The data being prepared and its history. Read it with session_state.working_data(), replace it with
    # session_state.set_working_data(); every change goes through recipe.record_step
    df: pd.DataFrame
    input_schema: InputSchema                                   # the columns as loaded, before any change
    recipe: list[RecipeStep] = field(default_factory=list)      # the steps applied so far, in order
    undo_history: list[UndoSnapshot] = field(default_factory=list)


# ---- Data splitting (data_splitting.py) -----------------------------------------------------------------------------

SetName = Literal["Train", "Validation", "Test"]
Fingerprint = tuple[tuple[str, ...], tuple[str, ...], int]      # (column names, dtypes, one number computed from every value)

class SplitPart(NamedTuple):
    X: pd.DataFrame     # the features
    y: pd.Series        # the target

@dataclass(eq=False)
class DataSplit:
    # The data as it was really split; the Data Splitting dropdowns can be changed afterwards.
    # Read it with session_state.data_split(), replace it with session_state.set_data_split()
    parts: dict[SetName, SplitPart]     # in the order Train, Validation (three-way split only), Test
    target: str                         # the column to predict
    fingerprint: Fingerprint            # of the data it was made from, to notice later changes (data_splitting.data_fingerprint)


# ---- Training (model_building.py), also used by evaluation and prediction --------------------------------------

ProblemType = Literal["Classification", "Regression"]

# The trained model: FLAML's AutoML search result, or a scikit-learn Pipeline whose last step is that AutoML
# (when Fill Missing Values or Scale Features was chosen at training time, model_building.add_training_preprocessing)
TrainedModel = AutoML | Pipeline


@dataclass(eq=False)
class TrainedRun:
    # One trained model and everything that belongs to it, so it is replaced or forgotten as a whole
    # (session_state.set_trained_run). Read it with session_state.trained_run()

    # Set once, by model_building.fit_and_store. These say what was really trained; the page's dropdowns can change later
    model: TrainedModel
    target: str                 # the column the model predicts
    problem_type: ProblemType
    metric_label: str           # what it was optimised for, as shown to users, e.g. "F1 Score"
    metric: str                 # FLAML's name for it, e.g. "macro_f1"
    balanced: bool              # True when rare classes were given more weight in training
    leaderboard: pd.DataFrame   # best validation score of each model type (model_building.automl_leaderboard)

    # Results, empty until the user asks for them
    predictions: dict[SetName, np.ndarray] = field(default_factory=dict)    # one entry per part of the split
    metrics: pd.DataFrame = field(default_factory=pd.DataFrame)             # one column per evaluation metric, one row per set
    importance: pd.DataFrame | None = None                                  # columns "feature", "mean", "std"
    cross_validation: tuple[np.ndarray | None, int | str] | None = None     # (scores, number of folds) or (None, why it failed)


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


# ---- Team use: sign-in, teams, shared projects and models (login.py, team_store.py, teams_ui.py, team_projects.py, team_models.py)
# Apart from User, each shape is a row of a database table (supabase_setup.sql). Dates are ISO text, e.g. "2026-12-15T10:30:00+00:00".

TeamRole = Literal["owner", "member"]

class User(TypedDict):
    # The signed-in person (login.current_user)
    email: str
    name: str

class TeamRow(TypedDict):
    # One row of the "teams" table
    id: str
    name: str
    owner_email: str
    created_at: str

class Team(TeamRow):
    # A team as one person sees it: its row plus that person's role in it (TeamStore.teams_for)
    role: TeamRole

class TeamMember(TypedDict):
    # One row of the "team_members" table: one person in one team
    team_id: str
    email: str
    role: TeamRole
    added_by: str
    added_at: str

class TeamProject(TypedDict):
    # One row of the "projects" table (supabase_setup.sql): describes a saved project, the file itself is in Storage.
    # st.session_state['team_project'] holds the row of the project that is open now
    id: str
    team_id: str
    name: str
    file_path: str
    size_bytes: int
    version: int            # goes up by one on every save; an older number means a teammate saved in between
    created_by: str
    created_at: str
    updated_by: str
    updated_at: str         # ISO date and time

class TeamModel(TypedDict):
    # One row of the "models" table (supabase_setup.sql): describes a saved model, the file itself is in Storage
    id: str
    team_id: str
    name: str
    project_name: str | None    # the team project that was open when the model was saved
    problem_type: ProblemType
    target: str                 # the column the model predicts
    metric: str | None          # what the model was optimised for, e.g. "Accuracy"
    score: float | None         # its best validation score for that metric (not the test score)
    file_path: str
    size_bytes: int
    trained_by: str
    trained_at: str             # ISO date and time
