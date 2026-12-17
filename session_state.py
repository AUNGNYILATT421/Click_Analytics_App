import streamlit as st
from schemas import DataSplit, TrainedRun, WorkingData

def initial_state() -> None:
    state_keys = {
        'working_data': None, 'data_split': None, 'trained_run': None,
        'problem_type': None, 'uploading_way': None, 'reset_1': False
    }
    for key, initial_value in state_keys.items():
        if key not in st.session_state:
            st.session_state[key] = initial_value

def working_data() -> WorkingData | None:
    # The loaded data with its recorded steps, or None on the start page
    return st.session_state.get('working_data')

def set_working_data(data: WorkingData) -> None:
    # Called when data is loaded or a project is opened. A split belongs to the data it was made from, so it goes too
    st.session_state['working_data'] = data
    set_data_split(None)

def data_split() -> DataSplit | None:
    # The current train/validation/test sets, or None if the data hasn't been split (or has changed since)
    return st.session_state.get('data_split')

def set_data_split(split: DataSplit | None) -> None:
    # The only place the split is replaced or forgotten. A model belongs to the split it was trained on, so it goes too
    st.session_state['data_split'] = split
    st.session_state['split_discarded'] = False     # data_splitting.discard_split_if_data_changed sets it to True
    set_trained_run(None)

def trained_run() -> TrainedRun | None:
    # The trained model with its settings and results, or None if there is no trained model
    return st.session_state.get('trained_run')

def set_trained_run(run: TrainedRun | None) -> None:
    # The only place the trained model is replaced (run) or forgotten (None). Its results live inside it, so none are left behind
    st.session_state['trained_run'] = run
    # Kept outside the run because it can also come from a team model; it belongs to the model used before this change
    st.session_state.pop('batch_prediction', None)
