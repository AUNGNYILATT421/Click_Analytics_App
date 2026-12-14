# Importing Libraries
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from utils import new_line, short_list
from data_check import class_balance, row_keys
from cross_validation import show_cross_validation
from flaml import AutoML
import io
import re
import logging
import joblib
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler

import threading
from collections.abc import Callable
from matplotlib.figure import Figure
from schemas import ModelBundle, ProblemType, TrainedModel, TrainedSettings

# Several users can use the app at the same time: Streamlit runs every browser session in the same Python process.
# FLAML's search keeps global state in that process, so two searches running at once break each other (one fails and the
# other stops early). Searches therefore take turns on the server, while everything else in the app runs in parallel.
# Separate processes would allow true parallel searches but would load the libraries and the data once per search,
# which the free cloud plan's memory cannot afford.
_SEARCH_LOCK = threading.Lock()
_queue_lock = threading.Lock()
_searches_waiting_or_running = 0

def _user_still_connected() -> bool:
    # A user who closes the tab while waiting keeps their place unless we check: their turn would then train a model that
    # nobody sees while everyone behind them waits. Streamlit reports whether the browser is still connected.
    try:
        from streamlit.runtime import get_instance
        from streamlit.runtime.scriptrunner import get_script_run_ctx
        return get_instance().is_active_session(get_script_run_ctx().session_id)
    except Exception:
        return True   # if Streamlit can't tell (e.g. in tests), assume the user is still there

def run_one_search_at_a_time(search: Callable[[], None]) -> None:
    # search: a function with no arguments that runs the model search; it is called once the server is free
    global _searches_waiting_or_running
    with _queue_lock:
        _searches_waiting_or_running += 1
    acquired = False
    try:
        acquired = _SEARCH_LOCK.acquire(blocking=False)
        if not acquired:
            waiting = st.empty()
            while not acquired:
                if not _user_still_connected():
                    logging.warning("A user left while waiting to train; their place in the queue was given up")
                    st.stop()
                # Updating the message each second also lets Streamlit stop this wait if the user reruns the page
                with _queue_lock:
                    others = _searches_waiting_or_running - 1
                waiting.info(f"The server is training a model for {others} other user{'s' if others != 1 else ''}. "
                             "Models are trained one at a time, so yours will start automatically as soon as the server is free "
                             "(with its full time budget).")
                acquired = _SEARCH_LOCK.acquire(timeout=1)
            waiting.empty()
            if not _user_still_connected():   # left during the last second of waiting
                logging.warning("A user left while waiting to train; their place in the queue was given up")
                st.stop()
        return search()
    finally:
        # Always give the turn back, even if the user leaves while waiting or training, so nobody waits forever
        if acquired:
            _SEARCH_LOCK.release()
        with _queue_lock:
            _searches_waiting_or_running -= 1

IMPUTE_STRATEGIES: dict[str, str] = {"Mean": "mean", "Median": "median", "Most Frequent": "most_frequent"}
SCALERS: dict[str, type] = {"Standard Scaling": StandardScaler, "MinMax Scaling": MinMaxScaler, "Robust Scaling": RobustScaler}

def add_training_preprocessing(model: AutoML) -> TrainedModel:
    # Returns the AutoML itself when no preprocessing was chosen, otherwise a Pipeline ending with it
    # Wrap the model in a Pipeline so filling and scaling are learned from X_train only (no test data leaks in)
    # and are saved inside the downloaded model
    impute = st.session_state.get('train_impute', "None")
    scale = st.session_state.get('train_scale', "None")

    steps = []
    if impute in IMPUTE_STRATEGIES:
        steps.append(("imputer", SimpleImputer(strategy=IMPUTE_STRATEGIES[impute])))
    if scale in SCALERS:
        steps.append(("scaler", SCALERS[scale]()))
    if not steps:
        return model

    # No set_output(transform="pandas") here: with pandas 3 it would give the data text-typed column names again,
    # which scikit-learn 1.4.2 (inside FLAML) can't read. FLAML works fine with the plain arrays instead
    return Pipeline(steps + [("model", model)])

def repeated_rows_summary() -> tuple[int, int]:
    # Returns (training rows that repeat another training row, validation/test rows identical to a training row)
    # Kept until the sets are rebuilt (hashing every row on every click would be wasteful)
    ss = st.session_state
    saved = ss.get('repeat_summary')
    if saved is not None and saved[0] == ss.get('sets_fingerprint'):
        return saved[1]
    train = row_keys(pd.concat([ss['X_train'], ss['y_train']], axis=1))
    held_out = [pd.concat([ss[X], ss[y]], axis=1) for X, y in (('X_val', 'y_val'), ('X_test', 'y_test')) if ss.get(X) is not None]
    result = (int(train.duplicated().sum()), sum(int(row_keys(rows).isin(train).sum()) for rows in held_out))
    ss['repeat_summary'] = (ss.get('sets_fingerprint'), result)
    return result

def held_out_sets() -> list[tuple[str, pd.DataFrame, pd.Series]]:
    # Returns (name, features, target) for the validation set (when there is one) and the test set
    ss = st.session_state
    return [(name, ss[X], ss[y]) for name, X, y in (("validation", 'X_val', 'y_val'), ("test", 'X_test', 'y_test'))
            if ss.get(X) is not None]

def find_training_problems() -> list[str]:
    # Each problem is a message in Markdown; an empty list means training can start.
    # The training rows are checked first: they are the rows the user changes, and fixing them fixes the validation/test
    # rows too (the steps are replayed on them). Problems only the validation/test rows have are explained separately,
    # because those rows can't be edited directly
    X, y = st.session_state['X_train'], st.session_state['y_train']
    data = pd.concat([X, y], axis=1)
    problems: list[str] = []

    # Repeated rows don't block training: they may be different records that look alike (see repeated_rows_summary)

    # Duplicate columns: same name. When a file has a repeated header,
    # pandas renames the copies "age" -> "age.1", "age.2", so those count as the same name
    names = [str(c) for c in data.columns]
    name_set = set(names)
    base = [re.sub(r"\.\d+$", "", n) if re.sub(r"\.\d+$", "", n) in name_set else n for n in names]
    # One pass with a dict instead of comparing every pair of columns (slow for thousands of columns)
    first_with_name, dup_pairs = {}, []
    for name, b in zip(names, base):
        if b in first_with_name:
            dup_pairs.append(f"`{name}` and `{first_with_name[b]}`")
        else:
            first_with_name[b] = name
    if dup_pairs:
        problems.append(f"**Duplicate columns:** {', '.join(dup_pairs)} have the same name. "
                        "Remove one column of each pair in **Exploratory Data Analysis → Delete Columns**.")

    text_cols = X.select_dtypes(exclude=[np.number, 'bool']).columns.tolist()
    if text_cols:
        problems.append(f"**Non-numeric features:** **`{text_cols}`** contain text. "
                        "Encode them in **Handling Categorical Data**, or remove them.")

    missing_cols = X.columns[X.isnull().any()].tolist()
    if missing_cols and st.session_state.get('train_impute', "None") == "None":
        problems.append(f"**Missing values:** **`{missing_cols}`** have missing values. "
                        "Handle them in **Missing Values**, or choose **Fill Missing Values** above.")
    if y.isnull().any():
        problems.append("**Missing values in the target:** please fill or drop them in **Missing Values**.")

    for name, X_held, y_held in held_out_sets():
        # Text only in these rows: e.g. a value the training rows never had, in a column that is numeric there
        text_only = [c for c in X_held.columns if c not in text_cols
                     and not (pd.api.types.is_numeric_dtype(X_held[c]) or pd.api.types.is_bool_dtype(X_held[c]))]
        if text_only:
            problems.append(f"**Text in the {name} rows:** **`{text_only}`** are numbers in the training rows but contain text "
                            f"in the {name} rows. Convert them with **Exploratory Data Analysis → Change Data Type**: "
                            f"{name} rows that can't be converted are then left out, with the reason.")
        # Missing only in these rows: the Missing Values section lists the training rows' gaps, so it can't offer them
        missing_only = [c for c in X_held.columns if c not in missing_cols and X_held[c].isnull().any()]
        if missing_only and st.session_state.get('train_impute', "None") == "None":
            problems.append(f"**Missing values in the {name} rows:** **`{missing_only}`** have no missing values in the training "
                            f"rows, but some in the {name} rows. Choose **Fill Missing Values** above: the fill value is "
                            "learned from the training rows.")

    return problems

def model_bundle(model: TrainedModel) -> ModelBundle:
    # The model together with everything needed to prepare raw new data. Collected while the page runs: the download
    # file itself is built later, when the button is clicked, and session state isn't available then
    from recipe import required_inputs
    ss = st.session_state
    schema, recipe, model_columns = ss.get('input_schema') or {}, list(ss.get('recipe', [])), list(ss['X_train'].columns)
    target = ss.get('target_variable')
    return {"format": "click-analytics-model", "version": 1, "model": model, "problem_type": ss.get('problem_type'),
            "target": target, "model_columns": model_columns, "input_schema": schema, "recipe": recipe,
            "needed_inputs": [c for c in required_inputs(recipe, list(schema), [str(c) for c in model_columns]) if c != target]}

def model_bytes(bundle: ModelBundle) -> bytes:
    # Serialize the bundle in memory (not to a shared file on disk). Use it outside the app with predict_with_bundle.py
    from importlib.metadata import version
    bundle = dict(bundle, packages={p: version(p) for p in ("flaml", "scikit-learn", "pandas", "numpy", "lightgbm", "xgboost", "catboost")})
    buffer = io.BytesIO()
    joblib.dump(bundle, buffer)
    return buffer.getvalue()

# Automated model training with FLAML: model types users can choose from (label -> FLAML name)
AUTOML_MODELS: dict[ProblemType, dict[str, str]] = {
    "Classification": {"LightGBM": "lgbm", "XGBoost": "xgboost", "XGBoost (limited depth)": "xgb_limitdepth",
                       "Random Forest": "rf", "Extra Trees": "extra_tree", "CatBoost": "catboost",
                       "Logistic Regression (L1)": "lrl1", "Logistic Regression (L2)": "lrl2", "K-Nearest Neighbors": "kneighbor"},
    "Regression": {"LightGBM": "lgbm", "XGBoost": "xgboost", "XGBoost (limited depth)": "xgb_limitdepth",
                   "Random Forest": "rf", "Extra Trees": "extra_tree", "CatBoost": "catboost", "K-Nearest Neighbors": "kneighbor"},
}
# FLAML's usual selection; slower K-Nearest Neighbors and L2 Logistic Regression are off by default
DEFAULT_AUTOML_MODELS: list[str] = ["LightGBM", "XGBoost", "XGBoost (limited depth)", "Random Forest", "Extra Trees", "CatBoost", "Logistic Regression (L1)"]
AUTOML_METRICS: dict[ProblemType, dict[str, str]] = {
    "Classification": {"Accuracy": "accuracy", "ROC AUC": "roc_auc", "F1 Score": "f1", "Log Loss": "log_loss"},
    "Regression": {"R2 Score": "r2", "Mean Absolute Error (MAE)": "mae", "Mean Squared Error (MSE)": "mse",
                   "Root Mean Squared Error (RMSE)": "rmse"},
}
# FLAML stores results as a loss: 1 - score for these "higher is better" metrics, the metric itself for the others
LOWER_IS_BETTER: set[str] = {"log_loss", "mae", "mse", "rmse"}

def flaml_metric(metric: str, y_train: pd.Series) -> str:
    # metric and the result are FLAML's metric names, e.g. "f1" -> "macro_f1"
    # ROC AUC and F1 need their multiclass versions when the target has more than two classes
    if pd.Series(y_train).nunique() > 2:
        return {"roc_auc": "roc_auc_ovr", "f1": "macro_f1"}.get(metric, metric)
    return metric

def automl_leaderboard(automl: AutoML, metric: str, metric_label: str, problem_type: ProblemType) -> pd.DataFrame:
    # Columns: "Model" and "Best validation <metric>"; rows numbered from 1
    # Best validation score of each model type FLAML tried, best first
    names = {v: k for k, v in AUTOML_MODELS[problem_type].items()}
    rows = []
    for estimator, loss in automl.best_loss_per_estimator.items():
        if loss is None or not np.isfinite(loss):
            continue
        score = loss if metric in LOWER_IS_BETTER else 1 - loss
        rows.append({"Model": names.get(estimator, estimator) + (" (selected)" if estimator == automl.best_estimator else ""),
                     f"Best validation {metric_label}": round(float(score), 4)})
    board = pd.DataFrame(rows)
    if not board.empty:
        board = board.sort_values(board.columns[1], ascending=metric in LOWER_IS_BETTER).reset_index(drop=True)
        board.index += 1
    return board

def fit_and_store(X_train: pd.DataFrame | None, y_train: pd.Series | None, problem_type: ProblemType,
                  metric_label: str, model_labels: list[str], time_budget: int) -> None:
    # metric_label and model_labels are the names shown to users (keys of AUTOML_METRICS / AUTOML_MODELS);
    # time_budget is in seconds. The result is stored in st.session_state, not returned
    # Mark the model as trained only after the search succeeds, so evaluation never uses a stale model
    if X_train is None or y_train is None:
        st.session_state['trained_model_bool'] = False
        st.error("Please split the data before training a model.")
        return

    metric = flaml_metric(AUTOML_METRICS[problem_type][metric_label], y_train)
    estimators = [AUTOML_MODELS[problem_type][label] for label in model_labels]
    settings = dict(task=problem_type.lower(), metric=metric, estimator_list=estimators, time_budget=time_budget, seed=42, verbose=0)

    # Balanced class weights: rows of rare classes count more (computed from the training set only)
    if problem_type == "Classification" and st.session_state.get('balance_classes') and class_balance(y_train)[0]:
        from sklearn.utils.class_weight import compute_sample_weight
        settings["sample_weight"] = compute_sample_weight("balanced", y_train)
    automl = AutoML()
    model = add_training_preprocessing(automl)
    # A Pipeline passes the search settings to its last step (the AutoML search) as "model__<setting>"
    fit_settings = {f"model__{k}": v for k, v in settings.items()} if isinstance(model, Pipeline) else settings

    def search() -> None:
        with st.spinner(f"Searching for the best model (up to {time_budget} seconds)..."):
            model.fit(X_train, y_train, **fit_settings)

    try:
        run_one_search_at_a_time(search)
    except Exception:
        # Full details go to the server logs; users see a friendly message
        logging.exception("Model training failed")
        st.session_state['trained_model'] = None
        st.session_state['trained_model_bool'] = False
        st.session_state['automl_leaderboard'] = None
        st.session_state['train_message'] = ("error", "Sorry, the model couldn't be trained with the current data and settings. "
                                                      "Please check your data and model options, then try again.")
        st.rerun()

    st.session_state['trained_model'] = model
    st.session_state['trained_model_bool'] = True
    # What the model was optimised for (used by cross-validation)
    st.session_state['trained_settings'] = TrainedSettings(metric_label, metric, problem_type, "sample_weight" in settings)
    st.session_state['automl_leaderboard'] = automl_leaderboard(automl, metric, metric_label, problem_type)

    # Forget cached predictions and metrics so the new model is evaluated from scratch
    st.session_state['lst_models_predictions'] = []
    st.session_state['models_with_eval'] = {}
    st.session_state['metrics_df'] = pd.DataFrame()
    st.session_state['perm_importance'] = None

    # Rerun so the Train Model button is enabled again; the message is shown after the rerun
    best = {v: k for k, v in AUTOML_MODELS[problem_type].items()}.get(automl.best_estimator, automl.best_estimator)
    st.session_state['train_message'] = ("success", f"Model Trained Successfully! The best model is **{best}**.")
    st.rerun()

def auc_score(model: TrainedModel, X: pd.DataFrame, y: pd.Series) -> float:
    # NaN when AUC isn't defined for this data
    # AUC is computed from predicted probabilities (not predicted labels); one-vs-rest for more than two classes
    from sklearn.metrics import roc_auc_score
    proba = model.predict_proba(X)
    try:
        if proba.shape[1] == 2:
            return roc_auc_score(y, proba[:, 1])
        return roc_auc_score(y, proba, multi_class="ovr", labels=model.classes_)
    except ValueError:
        return np.nan   # e.g. a set that contains only one class: AUC isn't defined

def plot_multiclass_roc(model: TrainedModel, X_test: pd.DataFrame, y_test: pd.Series) -> Figure:
    # One ROC curve per class (that class vs. all others) on the test set
    from sklearn.metrics import RocCurveDisplay
    proba = model.predict_proba(X_test)
    fig, ax = plt.subplots()
    for i, label in enumerate(model.classes_):
        RocCurveDisplay.from_predictions(y_test == label, proba[:, i], name=f"Class {label}", ax=ax)
    ax.set_title("ROC curves on the test set (each class vs. the rest)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    return fig

def show_permutation_importance(model: TrainedModel, X_test: pd.DataFrame, y_test: pd.Series) -> None:
    # Model-agnostic importance: how much the test score drops when one feature's values are shuffled
    from sklearn.inspection import permutation_importance
    score_name = "accuracy" if st.session_state.get('problem_type') == "Classification" else "R2 score"

    new_line()
    st.markdown("### Feature Importance")
    st.write(f"Permutation importance: how much the model's test {score_name} drops when one feature's values are randomly shuffled "
             "(10 repeats; the gray lines show the spread). Higher means the model relies on the feature more. "
             "Note: features that carry the same information can both look less important.")
    col1, col2, col3 = st.columns([1, 0.8, 1])
    if col2.button("Compute Feature Importance", use_container_width=True, key="perm_importance_apply"):
        with st.spinner("Computing feature importance..."):
            scoring = "accuracy" if st.session_state.get('problem_type') == "Classification" else "r2"
            result = permutation_importance(model, X_test, y_test, n_repeats=10, random_state=42, scoring=scoring)
        st.session_state['perm_importance'] = pd.DataFrame({"feature": X_test.columns.astype(str),
                                                            "mean": result.importances_mean,
                                                            "std": result.importances_std}).sort_values("mean", ascending=False)

    importance = st.session_state.get('perm_importance')
    if importance is not None:
        top = importance.head(20).iloc[::-1]   # most important feature at the top of the plot
        fig, ax = plt.subplots(figsize=(7, max(2.5, 0.35 * len(top) + 1)))
        ax.barh(top["feature"], top["mean"], xerr=top["std"], color="skyblue", ecolor="gray", capsize=3)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel(f"Drop in test {score_name}")
        ax.set_title("Permutation Feature Importance" + (f" (top 20 of {len(importance)})" if len(importance) > 20 else ""))
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

def display_model_building_options(X_train: pd.DataFrame | None, y_train: pd.Series | None) -> None:

    new_line()
    st.markdown("### Building the Model")
    new_line()
    with st.expander(" Model Building"):
        st.write("Automated machine learning (FLAML): the app tries several model types, tunes their settings within the "
                 "time budget, and keeps the model with the best validation score.")

        col1, col2 = st.columns(2)
        with col1:
            st.selectbox("Target Variable", [st.session_state['target_variable']], key='target_ml', help="The target variable is the variable that you want to predict")
        with col2:
            problem_type = st.selectbox("Problem Type", ["Select", "Classification", "Regression"], key='problem_type', help="The problem type is the type of problem that you want to solve")

        if problem_type not in ("Classification", "Regression"):
            return

        # Search settings (separate keys per problem type, since their options differ)
        col1, col2 = st.columns(2)
        with col1:
            metric_label = st.selectbox("Optimization Metric", list(AUTOML_METRICS[problem_type]), key=f'automl_metric_{problem_type}',
                                        help="The score FLAML tries to improve while comparing models on validation data.")
        with col2:
            time_budget = st.slider("Time Budget (seconds)", min_value=10, max_value=300, value=60, step=10, key='automl_time_budget',
                                    help="How long FLAML searches. More time lets it try more models and settings.")
        options = list(AUTOML_MODELS[problem_type])
        model_labels = st.multiselect("Models to Try", options, default=[m for m in DEFAULT_AUTOML_MODELS if m in options],
                                      key=f'automl_models_{problem_type}', help="FLAML only tries the model types selected here.")

        # Preprocessing learned from the training set only and saved inside the model
        col1, col2 = st.columns(2)
        with col1:
            st.selectbox("Fill Missing Values (Optional)", ["None"] + list(IMPUTE_STRATEGIES), key='train_impute',
                         help="Fills missing values using statistics from the training set only, so no test data leaks into training.")
        with col2:
            st.selectbox("Scale Features (Optional)", ["None"] + list(SCALERS), key='train_scale',
                         help="Scales features using statistics from the training set only, so no test data leaks into training.")

        # Imbalanced classes: accuracy can look good while the small classes are never predicted
        if problem_type == "Classification" and y_train is not None:
            minority, share = class_balance(y_train)
            if minority:
                st.info(f"**Imbalanced classes:** {short_list([str(c) for c in minority])} "
                        f"{'is' if len(minority) == 1 else 'are'} only {share:.0%} of the training rows"
                        f"{' (the smallest)' if len(minority) > 1 else ''}. A model can then score a high accuracy while rarely predicting "
                        f"{'it' if len(minority) == 1 else 'them'}. "
                        + ("Consider **F1 Score** or **ROC AUC** as the optimization metric, and " if metric_label == "Accuracy" else "You can ")
                        + "tick **Balance classes** so every class counts equally in training.")
                st.checkbox("Balance classes", value=False, key='balance_classes',
                            help="Gives the rows of smaller classes more weight in training (scikit-learn's 'balanced' weights), "
                                 "so the model doesn't ignore them. Nothing is added to or removed from the data.")

        # Repeated rows: explained, not blocked. Look-alike rows were kept in one set at the split, so rows that
        # match across sets can only come from a column deleted later (e.g. a name that was the only difference)
        within, across = repeated_rows_summary()
        if within:
            st.info(f"**Repeated rows:** {within:,} training rows repeat another training row. That's fine if they are "
                    "different records that look alike. If they are the same record saved twice, remove them in "
                    "**Exploratory Data Analysis → Remove Duplicate Rows**.")
        if across:
            st.info(f"**Rows in two sets:** {across:,} validation/test rows are identical to a training row. This happens when "
                    "a column deleted after the split was the only difference between them (for example a name). If they "
                    "are different records, the score is fair; if they are copies of the same record, the score is too optimistic.")

        # Block training until the data is ready, and tell the user why
        training_problems = find_training_problems()
        if training_problems:
            st.warning("**Training is disabled** until these issues are fixed:\n\n"
                       + "\n".join(f"- {problem}" for problem in training_problems))
        if not model_labels:
            st.info("Please select at least one model type in **Models to Try**.")

        # A click on Train Model starts a new run. Read the click from session state before drawing the button,
        # so the button can be drawn disabled for the whole training (a disabled button itself returns False)
        blocked = bool(training_problems) or not model_labels
        train_clicked = bool(st.session_state.get('train_model', False)) and not blocked
        col1, col2, col3 = st.columns([1, 0.7, 1])
        col2.button("Train Model", type="primary", disabled=blocked or train_clicked, key='train_model', use_container_width=True)
        if train_clicked:
            fit_and_store(X_train, y_train, problem_type, metric_label, model_labels, time_budget)

        # Shown after training reruns the page: the result, the leaderboard, and the trained model's download
        message = st.session_state.pop('train_message', None)
        if message:
            kind, text = message
            if kind == "success":
                st.success(text)
            else:
                st.error(text)
        trained = st.session_state.get('trained_model')
        board = st.session_state.get('automl_leaderboard')
        if trained is not None and board is not None and not board.empty:
            st.markdown("#### Leaderboard")
            st.write("The best validation score of each model type FLAML tried. The model marked (selected) is used for evaluation and prediction.")
            st.dataframe(board, use_container_width=True)
        if trained is not None:
            col1, col2, col3 = st.columns([1, 0.7, 1])
            bundle = model_bundle(trained)     # only references here; serialized when clicked
            col2.download_button("Download Model", lambda: model_bytes(bundle), "model.pkl", use_container_width=True, key='save_model',
                                 help="The model together with the recorded preparation steps. Use predict_with_bundle.py from this app's folder to predict raw new data with it.")
            show_cross_validation(trained, X_train, y_train)
