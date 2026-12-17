# data_splitting.py

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from utils import short_list
from data_check import near_leaks, NEAR_LEAK
from recipe import record_step
from schemas import DataSplit, Fingerprint, SetName, SplitPart
from session_state import data_split, set_data_split, working_data

def display_splitting_options(df: pd.DataFrame) -> tuple[str | None, str]:
    # Returns (target column, chosen split: "Select", "Train and Test" or "Train, Validation, and Test")
    st.markdown("### Data Splitting", unsafe_allow_html=True)
    
    target, sets = None, None
    col1, col2 = st.columns(2)
    with col1:
        target = st.selectbox("Select Target Variable", df.columns.tolist(), key='target', help="Target Variable is the variable that you want to predict.")
    with col2:
        sets = st.selectbox("Select The Split Sets", ["Select", "Train and Test", "Train, Validation, and Test"], key='sets', help="Train Set is the data used to train the model. Validation Set is the data used to validate the model. Test Set is the data used to test the model.")

    # Warn (but don't remove) when a feature is almost identical to the target
    suspicious = near_leaks(df, target) if target is not None else []
    if suspicious:
        st.warning(f"{short_list([str(c) for c in suspicious])} {'is' if len(suspicious) == 1 else 'are'} at least {NEAR_LEAK:.0%} correlated "
                   f"with the target **`{target}`**. A feature this close to the target is often built from it, or recorded after it is "
                   "known, and won't be available when predicting new data. If so, delete it before splitting; if not, you can keep it.")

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
        record_step({"op": "drop_columns", "columns": list(leaks), "label": f"Removed {list(leaks)} (100% correlated with the target)"}, df)
    return leaks

def show_removed_leaks(leaks: list[str], target: str) -> None:
    if leaks:
        st.warning(f"The features **`{leaks}`** are 100% correlated with the target **`{target}`**, so they would give the answer away "
                   "and the model wouldn't learn anything useful. They have been removed from the dataset.")

def data_fingerprint(df: pd.DataFrame) -> Fingerprint:
    # Changes whenever any value, column name or dtype changes
    return (tuple(map(str, df.columns)), tuple(map(str, df.dtypes)), int(pd.util.hash_pandas_object(df, index=True).sum()))

def plain_column_names(*frames: pd.DataFrame) -> None:
    # *frames: any number of DataFrames, changed in place
    # scikit-learn 1.4.2 (used inside FLAML) can't read pandas 3's text-typed column names,
    # so the split data stores its column names as plain Python objects
    for frame in frames:
        frame.columns = pd.Index(list(frame.columns), dtype=object)

def record_split(parts: dict[SetName, SplitPart], target: str) -> None:
    # Keep the split together with the fingerprint of the data it was made from
    set_data_split(DataSplit(parts, target, data_fingerprint(working_data().df)))

def discard_split_if_data_changed() -> None:
    # If the data changed after splitting, the split is out of date: discard it so Model Building stays hidden
    split = data_split()
    if split is not None and split.fingerprint != data_fingerprint(working_data().df):
        set_data_split(None)
        st.session_state['split_discarded'] = True

    if st.session_state.get('split_discarded'):
        st.warning("The data has changed since it was split, so the old split and any model trained on it have been discarded. "
                   "Please **split the data again** to continue to model building.")

def train_test_split_ui(df: pd.DataFrame, target: str, train_size: float, test_size: float) -> None:
    # train_size, test_size: shares of the rows, e.g. 0.8 and 0.2
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        if st.button("Split Data", type="primary"):
            leaks = remove_target_leaks(df, target)
            X_train, X_test, y_train, y_test = train_test_split(df.drop(target, axis=1), df[target], train_size=train_size, random_state=42)
            plain_column_names(X_train, X_test)
            record_split({"Train": SplitPart(X_train, y_train), "Test": SplitPart(X_test, y_test)}, target)
            st.success("Data Splitting Done!")
            show_removed_leaks(leaks, target)

            col1, col2 = st.columns(2)
            with col1:
                st.write("Train")
                st.write(f"X Train Shape: {X_train.shape}")
                st.write(f"y Train Shape: {y_train.shape}")
                train = pd.concat([X_train, y_train], axis=1)
                st.download_button("Download Train Set", lambda: train.to_csv(index=False).encode('utf-8'), "train.csv", "text/csv", key='train2', on_click="ignore")
            with col2:
                st.write("Test")
                st.write(f"X Test Shape: {X_test.shape}")
                st.write(f"y Test Shape: {y_test.shape}")
                test = pd.concat([X_test, y_test], axis=1)
                st.download_button("Download Test Set", lambda: test.to_csv(index=False).encode('utf-8'), "test.csv", "text/csv", key='test2', on_click="ignore")

def train_val_test_split_ui(df: pd.DataFrame, target: str, train_size: float, val_size: float, test_size: float) -> None:
    if float(train_size + val_size + test_size) != 1.0:
        st.error(f"The sum of Train, Validation, and Test sizes must be equal to 1.0, your sum is: **train** + **validation** + **test** = **{train_size}** + **{val_size}** + **{test_size}** = **{sum([train_size, val_size, test_size])}**")
    else:
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            if st.button("Split Data", type="primary", use_container_width=True):
                leaks = remove_target_leaks(df, target)
                X_train, X_rem, y_train, y_rem = train_test_split(df.drop(target, axis=1), df[target], train_size=train_size, random_state=42)
                X_val, X_test, y_val, y_test = train_test_split(X_rem, y_rem, train_size=val_size / (1.0 - train_size), random_state=42)
                plain_column_names(X_train, X_val, X_test)
                record_split({"Train": SplitPart(X_train, y_train), "Validation": SplitPart(X_val, y_val), "Test": SplitPart(X_test, y_test)}, target)
                st.success("Data Splitting Done!")
                show_removed_leaks(leaks, target)
                
                col1, col2, col3 = st.columns(3)

                with col1:
                    st.subheader("Train")
                    st.write(f"X Train Shape: {X_train.shape}")
                    st.write(f"y Train Shape: {y_train.shape}")
                    train = pd.concat([X_train, y_train], axis=1)
                    st.download_button("Download Train Set", lambda: train.to_csv(index=False).encode("utf-8"), "train.csv", "text/csv", key="train3", on_click="ignore")

                with col2:
                    st.subheader("Valid")
                    st.write(f"X Val Shape: {X_val.shape}")
                    st.write(f"y Val Shape: {y_val.shape}")
                    val = pd.concat([X_val, y_val], axis=1)
                    st.download_button("Download Validation Set", lambda: val.to_csv(index=False).encode("utf-8"), "validation.csv", "text/csv", key="val3", on_click="ignore")

                with col3:
                    st.subheader("Test")
                    st.write(f"X Test Shape: {X_test.shape}")
                    st.write(f"y Test Shape: {y_test.shape}")
                    test = pd.concat([X_test, y_test], axis=1)
                    st.download_button("Download Test Set", lambda: test.to_csv(index=False).encode("utf-8"), "test.csv", "text/csv", key="test3", on_click="ignore")


def split_data(df: pd.DataFrame) -> None:
    target, sets = display_splitting_options(df)

    if not (sets and target):
        return

    if sets == "Train and Test":
        col1, col2 = st.columns(2)

        with col1:
            train_size = st.number_input(
                "Train Size",
                min_value=0.05,
                max_value=0.95,
                value=0.7,
                step=0.05,
                key="train_size"
            )

        test_size = 1.0 - train_size

        train_test_split_ui(df, target, train_size, test_size)

    elif sets == "Train, Validation, and Test":
        col1, col2, col3 = st.columns(3)

        with col1:
            train_size = st.number_input(
                "Train Size",
                min_value=0.5,
                max_value=0.9,
                value=0.7,
                step=0.05,
                key="train_size_3"
            )

        # compute allowed remaining after train
        remaining = 1.0 - train_size

        # keep validation within [0.05, remaining-0.05] so test stays >= 0.05
        val_min = 0.05
        val_max = max(val_min, remaining - 0.05)

        # choose a default that's always valid
        val_default = min(0.15, val_max)
        val_default = max(val_min, val_default)

        with col2:
            val_size = st.number_input(
                "Validation Size",
                min_value=val_min,
                max_value=val_max,
                value=val_default,
                step=0.05,
                key="val_size"
            )

        test_size = 1.0 - train_size - val_size

        with col3:
            st.markdown("### Sizes")
            st.write(f"Train: {train_size:.2f}")
            st.write(f"Validation: {val_size:.2f}")
            st.write(f"Test: {test_size:.2f}")

        train_val_test_split_ui(df, target, train_size, val_size, test_size)

