# Importing Libraries
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from utils import new_line
from config import set_page_config
from session_state import initial_state
from data_loading import load_data
from scaling_functions import display_scaling_options
from transformation_functions import display_transformation_options
from feature_engineering import extract_feature, transform_feature, select_feature, show_dataframe
from data_splitting import split_data, discard_split_if_data_changed
from model_building import *
import eda_module
from missing_values_handler import handle_missing_values
from CTGD import handle_categorical_data
from recipe import build_input_schema
from prediction import show_prediction
from undo import checkpoint, show_steps_panel
from data_check import show_data_check
from guide import show_guide
from project_file import project_bytes, load_project, ProjectError
from login import require_login, show_account
from teams_ui import show_teams
from team_projects import show_open_project, show_save_project
from team_models import show_use_model, show_save_model

# Set configuration and initialize state
set_page_config()
initial_state()

# Sign-in: nothing below runs until the person has signed in with Google
user = require_login()
show_account(user)
team = show_teams(user)      # the team chosen in the sidebar (None if the user has no team yet)


# Logo 
col1, col2, col3 = st.columns([1, 0.45, 1])
col2.image("./assets/logo.png", use_container_width=True)
st.markdown("<h1 style='text-align: center; margin-top: 0;'>Click Analytics</h1>", unsafe_allow_html=True)

# Description
st.markdown("""Click Analytics lets you prepare data, train machine learning models, and predict new data without writing code.
The application checks your data at each step and explains what to fix before it can affect the results.""")
st.divider()


# Dataframe selection
st.markdown("<h2 align='center'> <b> Getting Started", unsafe_allow_html=True)
new_line(1)
st.write("Start by loading your data: **Upload File** or **Write URL** (a CSV or Excel file of up to 200 MB), or try the app with **Sample Data**.")
new_line(1)



# Uploading Way
uploading_way = st.session_state.uploading_way
col1, col2, col3 = st.columns(3,gap='large')

# Upload
def upload_click() -> None: st.session_state.uploading_way = "upload"
col1.button("Upload File", key="upload_file", use_container_width=True, on_click=upload_click)
        
# Sample data
def sample_click() -> None: st.session_state.uploading_way = "sample"
col2.button("Sample Data", key="sample_data", use_container_width=True, on_click=sample_click)

# URL
def url_click() -> None: st.session_state.uploading_way = "url"
col3.button("Write URL", key="write_url", use_container_width=True, on_click=url_click)



# No Data
if st.session_state.df is None:

    # Upload
    if uploading_way == "upload":
        uploaded_file = st.file_uploader("Upload the Dataset", type=["csv", "xlsx", "xls", "zip"],
                                         help="A CSV or Excel file, or a project saved with Save Project (.zip).")
        if uploaded_file:
            if uploaded_file.name.lower().endswith(".zip"):
                # A saved project: the data plus the recorded steps (split and train again after opening)
                try:
                    df, schema, recipe = load_project(uploaded_file)
                    st.session_state['input_schema'], st.session_state['recipe'] = schema, recipe
                    st.session_state.df = df
                    st.session_state['project_message'] = (f"Project opened: {len(df):,} rows × {df.shape[1]:,} columns and "
                                                           f"{len(recipe)} recorded steps. Split the data and train a model to continue.")
                except ProjectError as e:
                    st.error(f"This project can't be opened: {e}.")
            else:
                try:
                    df = load_data(uploaded_file)
                    st.session_state.df = df
                except Exception as e:
                    st.error(f"Error loading the file: {e}")

    # Sample data: small datasets bundled with scikit-learn (no download needed)
    elif uploading_way == "sample":
        from sklearn import datasets
        samples = {"Breast Cancer (classification, 569 rows)": datasets.load_breast_cancer,
                   "Wine (3-class classification, 178 rows)": datasets.load_wine,
                   "Diabetes (regression, 442 rows)": datasets.load_diabetes}
        choice = st.selectbox("Choose a sample dataset", list(samples), index=None, placeholder="Choose…")
        if choice:
            st.session_state.df = samples[choice](as_frame=True).frame

    # URL
    elif uploading_way == "url":
        url = st.text_input("Enter URL")
        if url:
            try:
                df = load_data(url)
                st.session_state.df = df
            except Exception as e:
                st.error(f"Error loading the URL: {e}")

    # The current team's saved projects and models
    show_open_project(user, team)
    show_use_model(user, team)
    
    
# Dataframe
if st.session_state.df is not None:

    # Remember the columns as loaded, before any changes (for the prediction form), and start recording the steps
    if st.session_state.get('input_schema') is None:
        st.session_state['input_schema'] = build_input_schema(st.session_state.df)
        st.session_state['recipe'] = []

    # Keep a copy of the data after each step, for Undo (a step applied in the previous run is captured here)
    checkpoint()

    # Re-initialize the variables from the state
    df = st.session_state.df
    X_train = st.session_state.X_train
    X_test = st.session_state.X_test
    y_train = st.session_state.y_train
    y_test = st.session_state.y_test
    X_val = st.session_state.X_val
    y_val = st.session_state.y_val
    trained_model = st.session_state.trained_model
    is_train = st.session_state.is_train
    is_test = st.session_state.is_test
    is_val = st.session_state.is_val
    model = st.session_state.model
    show_eval = st.session_state.show_eval
    y_pred_train = st.session_state.y_pred_train
    y_pred_test = st.session_state.y_pred_test
    y_pred_val = st.session_state.y_pred_val
    metrics_df = st.session_state.metrics_df

    st.divider()
    new_line()
    message = st.session_state.pop('project_message', None)
    if message:
        st.success(message)

    # Common data problems, in plain language
    show_data_check(df)

    # Call to the EDA module function
    eda_module.show_eda(df)


    # Missing Values
    handle_missing_values(df)


    # Encoding
    handle_categorical_data(st, df)


    # Scaling
    new_line()
    st.markdown("### Scaling", unsafe_allow_html=True)
    new_line()
    with st.expander("Show Scaling"):
        new_line()

        # Scaling Methods
        display_scaling_options(st, df)


    # Data Transformation
    display_transformation_options(st, df)


    
    # Feature Engineering
    new_line()
    st.markdown("### Feature Engineering", unsafe_allow_html=True)
    new_line()
    with st.expander("Show Feature Engineering"):
        df = extract_feature(df)
        df = transform_feature(df)
        df = select_feature(df)
        show_dataframe(df)


    # Data Splitting
    split_data(df)
    discard_split_if_data_changed()

    # Building the model
    from model_building import *
    # The keys always exist (initial_state sets them to None), so check that the data has actually been split
    if st.session_state.X_train is not None and st.session_state.y_train is not None:
        display_model_building_options(st.session_state.X_train, st.session_state.y_train)


    # Evaluation
    if st.session_state['trained_model_bool']:
        st.markdown("### Evaluation")
        new_line()
        with st.expander("Model Evaluation"):
            # Use the model trained in this session (not a shared file on disk)
            model = st.session_state['trained_model']

            # Re-read: training may have reset the metrics earlier in this run
            metrics_df = st.session_state['metrics_df']

            if "lst_models_predictions" not in st.session_state:
                st.session_state.lst_models_predictions = []

            if str(model) not in st.session_state.lst_models_predictions:
                
                st.session_state.lst_models_predictions.append(str(model))
                st.session_state.lst_models.append(str(model))
                if str(model) not in st.session_state.models_with_eval.keys():
                    st.session_state.models_with_eval[str(model)] = []

                # Predictions
                if st.session_state["split_sets"] == "Train, Validation, and Test":
                        
                        st.session_state.all_the_process += f"""
# Predictions
y_pred_train = model.predict(X_train)
y_pred_val = model.predict(X_val)
y_pred_test = model.predict(X_test)
\n """
                        y_pred_train = model.predict(X_train)
                        st.session_state.y_pred_train = y_pred_train
                        y_pred_val = model.predict(X_val)
                        st.session_state.y_pred_val = y_pred_val
                        y_pred_test = model.predict(X_test)
                        st.session_state.y_pred_test = y_pred_test


                elif st.session_state["split_sets"] == "Train and Test":
                    
                    st.session_state.all_the_process += f"""
# Predictions 
y_pred_train = model.predict(X_train)
y_pred_test = model.predict(X_test)
\n """  
                    
                    y_pred_train = model.predict(X_train)
                    st.session_state.y_pred_train = y_pred_train
                    y_pred_test = model.predict(X_test)
                    st.session_state.y_pred_test = y_pred_test

            # What the model was really trained as, not the Problem Type dropdown: that can be changed after training
            trained_type = st.session_state['trained_settings'][2]

            # Choose Evaluation Metric
            if trained_type == "Classification":
                evaluation_metric = st.multiselect("Evaluation Metric", ["Accuracy", "Precision", "Recall", "F1 Score", "AUC Score"], key='evaluation_metric')

                # 0/1 targets use the usual binary scores; other targets average the score over all classes
                average = 'binary' if set(pd.Series(y_train).unique()) <= {0, 1} else 'weighted'

            elif trained_type == "Regression":
                evaluation_metric = st.multiselect("Evaluation Metric", ["Mean Absolute Error (MAE)", "Mean Squared Error (MSE)", "Root Mean Squared Error (RMSE)", "R2 Score"], key='evaluation_metric')

            
            col1, col2, col3 = st.columns([1, 0.6, 1])
            
            st.session_state.show_eval = True
                
            
            if evaluation_metric != []:
                

                for metric in evaluation_metric:


                        if metric == "Accuracy":

                            # Check if Accuary is element of the list of that model
                            if "Accuracy" not in st.session_state.models_with_eval[str(model)]:

                                st.session_state.models_with_eval[str(model)].append("Accuracy")

                                if st.session_state["split_sets"] == "Train, Validation, and Test":

                                    st.session_state.all_the_process += f"""
# Evaluation - Accuracy 
from sklearn.metrics import accuracy_score
print("Accuracy Score on Train Set: ", accuracy_score(y_train, y_pred_train))
print("Accuracy Score on Validation Set: ", accuracy_score(y_val, y_pred_val))
print("Accuracy Score on Test Set: ", accuracy_score(y_test, y_pred_test))
\n """
                                    from sklearn.metrics import accuracy_score
                                    train_acc = accuracy_score(y_train, y_pred_train)
                                    val_acc = accuracy_score(y_val, y_pred_val)
                                    test_acc = accuracy_score(y_test, y_pred_test)

                                    metrics_df[metric] = [train_acc, val_acc, test_acc]
                                    st.session_state['metrics_df'] = metrics_df


                                else:
                                    st.session_state.all_the_process += f"""
# Evaluation - Accuracy
from sklearn.metrics import accuracy_score
print("Accuracy Score on Train Set: ", accuracy_score(y_train, y_pred_train))
print("Accuracy Score on Test Set: ", accuracy_score(y_test, y_pred_test))
\n """

                                    from sklearn.metrics import accuracy_score
                                    train_acc = accuracy_score(y_train, y_pred_train)
                                    test_acc = accuracy_score(y_test, y_pred_test)

                                    metrics_df[metric] = [train_acc, test_acc]
                                    st.session_state['metrics_df'] = metrics_df


                        elif metric == "Precision":
                            
                            if "Precision" not in st.session_state.models_with_eval[str(model)]:
                                
                                st.session_state.models_with_eval[str(model)].append("Precision")

                                if st.session_state["split_sets"] == "Train, Validation, and Test":

                                    st.session_state.all_the_process += f"""
# Evaluation - Precision
from sklearn.metrics import precision_score
print("Precision Score on Train Set: ", precision_score(y_train, y_pred_train, average='{average}'))
print("Precision Score on Validation Set: ", precision_score(y_val, y_pred_val, average='{average}'))
print("Precision Score on Test Set: ", precision_score(y_test, y_pred_test, average='{average}'))
\n """
                                    from sklearn.metrics import precision_score
                                    train_prec = precision_score(y_train, y_pred_train, average=average)
                                    val_prec = precision_score(y_val, y_pred_val, average=average)
                                    test_prec = precision_score(y_test, y_pred_test, average=average)

                                    metrics_df[metric] = [train_prec, val_prec, test_prec]
                                    st.session_state['metrics_df'] = metrics_df
                                    
                                else:
                                    st.session_state.all_the_process += f"""
# Evaluation - Precision
from sklearn.metrics import precision_score
print("Precision Score on Train Set: ", precision_score(y_train, y_pred_train, average='{average}'))
print("Precision Score on Test Set: ", precision_score(y_test, y_pred_test, average='{average}'))
\n """
                                    from sklearn.metrics import precision_score
                                    train_prec = precision_score(y_train, y_pred_train, average=average)
                                    test_prec = precision_score(y_test, y_pred_test, average=average)

                                    metrics_df[metric] = [train_prec, test_prec]
                                    st.session_state['metrics_df'] = metrics_df


                        elif metric == "Recall":

                            if "Recall" not in st.session_state.models_with_eval[str(model)]:

                                st.session_state.models_with_eval[str(model)].append("Recall")
                            
                                if st.session_state["split_sets"] == "Train, Validation, and Test":

                                    st.session_state.all_the_process += f"""
# Evaluation - Recall
from sklearn.metrics import recall_score
print("Recall Score on Train Set: ", recall_score(y_train, y_pred_train, average='{average}'))
print("Recall Score on Validation Set: ", recall_score(y_val, y_pred_val, average='{average}'))
print("Recall Score on Test Set: ", recall_score(y_test, y_pred_test, average='{average}'))
\n """
                                    from sklearn.metrics import recall_score
                                    train_rec = recall_score(y_train, y_pred_train, average=average)
                                    val_rec = recall_score(y_val, y_pred_val, average=average)
                                    test_rec = recall_score(y_test, y_pred_test, average=average)

                                    metrics_df[metric] = [train_rec, val_rec, test_rec]
                                    st.session_state['metrics_df'] = metrics_df

                                else:
                                    st.session_state.all_the_process += f"""
# Evaluation - Recall
from sklearn.metrics import recall_score
print("Recall Score on Train Set: ", recall_score(y_train, y_pred_train, average='{average}'))
print("Recall Score on Test Set: ", recall_score(y_test, y_pred_test, average='{average}'))
\n """
                                    from sklearn.metrics import recall_score
                                    train_rec = recall_score(y_train, y_pred_train, average=average)
                                    test_rec = recall_score(y_test, y_pred_test, average=average)

                                    metrics_df[metric] = [train_rec, test_rec]
                                    st.session_state['metrics_df'] = metrics_df


                        elif metric == "F1 Score":

                            if "F1 Score" not in st.session_state.models_with_eval[str(model)]:

                                st.session_state.models_with_eval[str(model)].append("F1 Score")
                            
                                if st.session_state["split_sets"] == "Train, Validation, and Test":

                                    st.session_state.all_the_process += f"""
# Evaluation - F1 Score
from sklearn.metrics import f1_score
print("F1 Score on Train Set: ", f1_score(y_train, y_pred_train, average='{average}'))
print("F1 Score on Validation Set: ", f1_score(y_val, y_pred_val, average='{average}'))
print("F1 Score on Test Set: ", f1_score(y_test, y_pred_test, average='{average}'))
\n """
                                    from sklearn.metrics import f1_score
                                    train_f1 = f1_score(y_train, y_pred_train, average=average)
                                    val_f1 = f1_score(y_val, y_pred_val, average=average)
                                    test_f1 = f1_score(y_test, y_pred_test, average=average)

                                    metrics_df[metric] = [train_f1, val_f1, test_f1]
                                    st.session_state['metrics_df'] = metrics_df

                                else:
                                    st.session_state.all_the_process += f"""
# Evaluation - F1 Score
from sklearn.metrics import f1_score
print("F1 Score on Train Set: ", f1_score(y_train, y_pred_train, average='{average}'))
print("F1 Score on Test Set: ", f1_score(y_test, y_pred_test, average='{average}'))
\n """
                                    from sklearn.metrics import f1_score
                                    train_f1 = f1_score(y_train, y_pred_train, average=average)
                                    test_f1 = f1_score(y_test, y_pred_test, average=average)

                                    metrics_df[metric] = [train_f1, test_f1]
                                    st.session_state['metrics_df'] = metrics_df


                        elif metric == "AUC Score":

                            if "AUC Score" not in st.session_state.models_with_eval[str(model)]:

                                st.session_state.models_with_eval[str(model)].append("AUC Score")
                            
                                if st.session_state["split_sets"] == "Train, Validation, and Test":

                                    st.session_state.all_the_process += f"""
# Evaluation - AUC Score
from sklearn.metrics import roc_auc_score
# AUC uses predicted probabilities (for more than two classes: multi_class="ovr")
print("AUC Score on Train Set: ", roc_auc_score(y_train, model.predict_proba(X_train)[:, 1]))
print("AUC Score on Validation Set: ", roc_auc_score(y_val, model.predict_proba(X_val)[:, 1]))
print("AUC Score on Test Set: ", roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]))
\n """
                                    from sklearn.metrics import roc_auc_score
                                    train_auc = auc_score(model, X_train, y_train)
                                    val_auc = auc_score(model, X_val, y_val)
                                    test_auc = auc_score(model, X_test, y_test)

                                    metrics_df[metric] = [train_auc, val_auc, test_auc]
                                    st.session_state['metrics_df'] = metrics_df

                                else:
                                    st.session_state.all_the_process += f"""
# Evaluation - AUC Score
from sklearn.metrics import roc_auc_score
# AUC uses predicted probabilities (for more than two classes: multi_class="ovr")
print("AUC Score on Train Set: ", roc_auc_score(y_train, model.predict_proba(X_train)[:, 1]))
print("AUC Score on Test Set: ", roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]))
\n """
                                    from sklearn.metrics import roc_auc_score
                                    train_auc = auc_score(model, X_train, y_train)
                                    test_auc = auc_score(model, X_test, y_test)

                                    metrics_df[metric] = [train_auc, test_auc]
                                    st.session_state['metrics_df'] = metrics_df
                            

                        elif metric == "Mean Absolute Error (MAE)":

                            if "Mean Absolute Error (MAE)" not in st.session_state.models_with_eval[str(model)]:

                                st.session_state.models_with_eval[str(model)].append("Mean Absolute Error (MAE)")
                            
                                if st.session_state["split_sets"] == "Train, Validation, and Test":

                                    st.session_state.all_the_process += f"""
# Evaluation - MAE
from sklearn.metrics import mean_absolute_error
print("MAE on Train Set: ", mean_absolute_error(y_train, y_pred_train))
print("MAE on Validation Set: ", mean_absolute_error(y_val, y_pred_val))
print("MAE on Test Set: ", mean_absolute_error(y_test, y_pred_test))
\n """
                                    from sklearn.metrics import mean_absolute_error
                                    train_mae = mean_absolute_error(y_train, y_pred_train)
                                    val_mae = mean_absolute_error(y_val, y_pred_val)
                                    test_mae = mean_absolute_error(y_test, y_pred_test)

                                    metrics_df[metric] = [train_mae, val_mae, test_mae]
                                    st.session_state['metrics_df'] = metrics_df

                                else:
                                    st.session_state.all_the_process += f"""
# Evaluation - MAE
from sklearn.metrics import mean_absolute_error
print("MAE on Train Set: ", mean_absolute_error(y_train, y_pred_train))
print("MAE on Test Set: ", mean_absolute_error(y_test, y_pred_test))
\n """
                                    from sklearn.metrics import mean_absolute_error
                                    train_mae = mean_absolute_error(y_train, y_pred_train)
                                    test_mae = mean_absolute_error(y_test, y_pred_test)

                                    metrics_df[metric] = [train_mae, test_mae]
                                    st.session_state['metrics_df'] = metrics_df


                        elif metric == "Mean Squared Error (MSE)":

                            if "Mean Squared Error (MSE)" not in st.session_state.models_with_eval[str(model)]:
                                
                                st.session_state.models_with_eval[str(model)].append("Mean Squared Error (MSE)")

                            
                                if st.session_state["split_sets"] == "Train, Validation, and Test":

                                    st.session_state.all_the_process += f"""
# Evaluation - MSE
from sklearn.metrics import mean_squared_error
print("MSE on Train Set: ", mean_squared_error(y_train, y_pred_train))
print("MSE on Validation Set: ", mean_squared_error(y_val, y_pred_val))
print("MSE on Test Set: ", mean_squared_error(y_test, y_pred_test))
\n """
                                    from sklearn.metrics import mean_squared_error
                                    train_mse = mean_squared_error(y_train, y_pred_train)
                                    val_mse = mean_squared_error(y_val, y_pred_val)
                                    test_mse = mean_squared_error(y_test, y_pred_test)

                                    metrics_df[metric] = [train_mse, val_mse, test_mse]
                                    st.session_state['metrics_df'] = metrics_df

                                else:

                                    st.session_state.all_the_process += f"""
# Evaluation - MSE
from sklearn.metrics import mean_squared_error
print("MSE on Train Set: ", mean_squared_error(y_train, y_pred_train))
print("MSE on Test Set: ", mean_squared_error(y_test, y_pred_test))
\n """
                                    from sklearn.metrics import mean_squared_error
                                    train_mse = mean_squared_error(y_train, y_pred_train)
                                    test_mse = mean_squared_error(y_test, y_pred_test)

                                    metrics_df[metric] = [train_mse, test_mse]
                                    st.session_state['metrics_df'] = metrics_df


                        elif metric == "Root Mean Squared Error (RMSE)":

                            if "Root Mean Squared Error (RMSE)" not in st.session_state.models_with_eval[str(model)]:

                                st.session_state.models_with_eval[str(model)].append("Root Mean Squared Error (RMSE)")
                            
                                if st.session_state["split_sets"] == "Train, Validation, and Test":

                                    st.session_state.all_the_process += f"""
# Evaluation - RMSE
from sklearn.metrics import mean_squared_error
print("RMSE on Train Set: ", np.sqrt(mean_squared_error(y_train, y_pred_train)))
print("RMSE on Validation Set: ", np.sqrt(mean_squared_error(y_val, y_pred_val)))
print("RMSE on Test Set: ", np.sqrt(mean_squared_error(y_test, y_pred_test)))
\n """
                                    from sklearn.metrics import mean_squared_error
                                    train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
                                    val_rmse = np.sqrt(mean_squared_error(y_val, y_pred_val))
                                    test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))

                                    metrics_df[metric] = [train_rmse, val_rmse, test_rmse]
                                    st.session_state['metrics_df'] = metrics_df

                                else:

                                    st.session_state.all_the_process += f"""
# Evaluation - RMSE
from sklearn.metrics import mean_squared_error
print("RMSE on Train Set: ", np.sqrt(mean_squared_error(y_train, y_pred_train)))
print("RMSE on Test Set: ", np.sqrt(mean_squared_error(y_test, y_pred_test)))
\n """
                                    from sklearn.metrics import mean_squared_error
                                    train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
                                    test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))

                                    metrics_df[metric] = [train_rmse, test_rmse]
                                    st.session_state['metrics_df'] = metrics_df

                            
                        elif metric == "R2 Score":

                            if "R2 Score" not in st.session_state.models_with_eval[str(model)]:

                                st.session_state.models_with_eval[str(model)].append("R2 Score")
                            
                                if st.session_state["split_sets"] == "Train, Validation, and Test":

                                    st.session_state.all_the_process += f"""
# Evaluation - R2 Score
from sklearn.metrics import r2_score
print("R2 Score on Train Set: ", r2_score(y_train, y_pred_train))
print("R2 Score on Validation Set: ", r2_score(y_val, y_pred_val))
print("R2 Score on Test Set: ", r2_score(y_test, y_pred_test))
\n """
                                    from sklearn.metrics import r2_score
                                    train_r2 = r2_score(y_train, y_pred_train)
                                    val_r2 = r2_score(y_val, y_pred_val)
                                    test_r2 = r2_score(y_test, y_pred_test)

                                    metrics_df[metric] = [train_r2, val_r2, test_r2]
                                    st.session_state['metrics_df'] = metrics_df

                                else:

                                    st.session_state.all_the_process += f"""
# Evaluation - R2 Score
from sklearn.metrics import r2_score
print("R2 Score on Train Set: ", r2_score(y_train, y_pred_train))
print("R2 Score on Test Set: ", r2_score(y_test, y_pred_test))
\n """
                                    from sklearn.metrics import r2_score
                                    train_r2 = r2_score(y_train, y_pred_train)
                                    test_r2 = r2_score(y_test, y_pred_test)

                                    metrics_df[metric] = [train_r2, test_r2]
                                    st.session_state['metrics_df'] = metrics_df



                # Show Evaluation Metric
                if show_eval:
                    new_line()
                    col1, col2, col3 = st.columns([0.5, 1, 0.5])
                    st.markdown("### Evaluation Metric")

                    if st.session_state["split_sets"] == "Train, Validation, and Test":
                        st.session_state['metrics_df'].index = ['Train', 'Validation', 'Test']
                        st.write(st.session_state['metrics_df'])

                    elif st.session_state["split_sets"] == "Train and Test":
                        st.session_state['metrics_df'].index = ['Train', 'Test']
                        st.write(st.session_state['metrics_df'])

                    


                    # Show Evaluation Metric Plot
                    new_line()
                    st.markdown("### Evaluation Metric Plot")
                    # One small bar chart per metric, each with its own scale: metrics such as MSE (thousands) and
                    # R² (0 to 1) can't share an axis. Bars, because Train / Validation / Test are categories, not a trend.
                    import altair as alt
                    metrics_df = st.session_state['metrics_df']
                    sets, metrics = list(metrics_df.index), list(metrics_df.columns)
                    long = metrics_df.rename_axis("Set").reset_index().melt("Set", var_name="Metric", value_name="Score")
                    set_colors = {"Train": "#2a78d6", "Validation": "#1baf7a", "Test": "#eb6834"}   # fixed colour per set
                    columns = {1: 1, 2: 2, 4: 2}.get(len(metrics), 3)            # charts per row on a wide screen
                    base = alt.Chart().encode(x=alt.X("Set:N", sort=sets, title=None, axis=alt.Axis(labelAngle=0)),
                                              y=alt.Y("Score:Q", title=None, scale=alt.Scale(zero=True, nice=False)))
                    bars = base.mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, size=34).encode(
                        color=alt.Color("Set:N", scale=alt.Scale(domain=sets, range=[set_colors.get(s, "#6250d6") for s in sets]), legend=None),
                        tooltip=["Metric", "Set", alt.Tooltip("Score:Q", format=",.4f")])
                    labels = base.mark_text(dy=-7, fontSize=11, color="#1A2532").encode(text=alt.Text("Score:Q", format=",.4~f"))
                    # An invisible point 15% above the tallest bar of each chart leaves room for the value labels
                    long["Room"] = long.groupby("Metric")["Score"].transform("max").clip(lower=0) * 1.15
                    headroom = alt.Chart().mark_point(opacity=0).encode(y=alt.Y("Room:Q", title=None))
                    # Each metric gets its own chart in a Streamlit column that stretches to the column's width.
                    # On a phone the columns stack, so every chart is as wide as the screen instead of being cut off.
                    for start in range(0, len(metrics), columns):
                        for col, metric_name in zip(st.columns(columns), metrics[start:start + columns]):
                            chart = alt.layer(bars, labels, headroom, data=long[long["Metric"] == metric_name]).properties(
                                height=170, title=alt.TitleParams(metric_name, fontSize=13, fontWeight="bold", anchor="middle"))
                            col.altair_chart(chart, width="stretch")

                    # Show ROC Curve as plot
                    if "AUC Score" in evaluation_metric:
                        from sklearn.metrics import RocCurveDisplay
                        st.markdown("### ROC Curve")
                        new_line()
                        
                        # More than two classes: one curve per class on the test set
                        if len(model.classes_) > 2:
                            col1, col2, col3 = st.columns([0.2, 1, 0.2])
                            col2.pyplot(plot_multiclass_roc(model, X_test, y_test))

                        elif st.session_state["split_sets"] == "Train, Validation, and Test":

                            # Show the ROC curve plot without any columns
                            col1, col2, col3 = st.columns([0.2, 1, 0.2])
                            fig, ax = plt.subplots()
                            RocCurveDisplay.from_estimator(model, X_train, y_train, ax=ax)
                            RocCurveDisplay.from_estimator(model, X_val, y_val, ax=ax)
                            RocCurveDisplay.from_estimator(model, X_test, y_test, ax=ax)
                            ax.legend(['Train', 'Validation', 'Test'])
                            col2.pyplot(fig)

                        elif st.session_state["split_sets"] == "Train and Test":

                            # Show the ROC curve plot without any columns
                            col1, col2, col3 = st.columns([0.2, 1, 0.2])
                            fig, ax = plt.subplots()
                            RocCurveDisplay.from_estimator(model, X_train, y_train, ax=ax)
                            RocCurveDisplay.from_estimator(model, X_test, y_test, ax=ax)
                            ax.legend(['Train', 'Test'])
                            col2.pyplot(fig)

                            

                    # Show Confusion Matrix as plot
                    if trained_type == "Classification":
                        # from sklearn.metrics import plot_confusion_matrix
                        from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
                        st.markdown("### Confusion Matrix")
                        new_line()

                        cm = confusion_matrix(y_test, y_pred_test)
                        col1, col2, col3 = st.columns([0.2,1,0.2])
                        fig, ax = plt.subplots()
                        ConfusionMatrixDisplay.from_predictions(y_test, y_pred_test, ax=ax)
                        col2.pyplot(fig)
                        
                        # Show the confusion matrix plot without any columns
                        # col1, col2, col3 = st.columns([0.2, 1, 0.2])
                        # fig, ax = plt.subplots()
                        # plot_confusion_matrix(model, X_test, y_test, ax=ax)
                        # col2.pyplot(fig)

            # Feature Importance (works for every model, including Pipelines)
            show_permutation_importance(model, st.session_state.X_test, st.session_state.y_test)

                     
    # Prediction on one new row, once a model is trained
    if st.session_state['trained_model_bool']:
        show_prediction()

    st.divider()
    col1, col2, col4, col3 = st.columns(4, gap='small')

    if col1.button("Show Data", use_container_width=True):
        new_line()
        st.subheader("Current Data")
        st.write("The data as it is now, after the changes applied so far. This is the data used to build the model.")
        new_line()
        st.dataframe(df, use_container_width=True)

    # Build the CSV in memory instead of writing df.csv to disk on every rerun
    # Build the CSV only when the button is clicked: converting a wide DataFrame on every rerun is slow
    df_for_download = st.session_state.df
    if col2.download_button("Download Data (CSV)", lambda: df_for_download.to_csv(index=False).encode('utf-8'), "df.csv", key='save_df', use_container_width=True):
        st.success("Download started.")

    # Save the data and the recorded steps to continue later (built only when clicked)
    # The file is built when clicked, outside the page run where session state isn't available: pass the values now
    project = (st.session_state.df, st.session_state['input_schema'], list(st.session_state['recipe']))
    col4.download_button("Save Project", lambda: project_bytes(*project),
                         "click_analytics_project.zip", key='save_project', use_container_width=True,
                         help="Saves the data and the recorded steps. Open it later with Upload File. The trained model isn't saved: split and train again.")

    show_save_project(user, team)
    show_save_model(user, team)

    if col3.button("Reset App", use_container_width=True):
        new_line()
        st.subheader("Reset")
        st.write("This clears the data, the applied steps, and any trained model, and starts over. Unsaved work is lost.")
        new_line()
        st.session_state.reset_1 = True

    if st.session_state.reset_1:
        col1, col2, col3 = st.columns(3)
        if col2.button("Confirm Reset", use_container_width=True, key='reset'):
            st.session_state.df = None
            st.session_state.clear()
            if team is not None:
                st.session_state["select_team"] = team["id"]    # stay in the same team (teams_ui.show_teams)
            st.rerun()

    # The sidebar: the workflow guide, then the steps applied so far with Undo.
    # Drawn last, so a step applied, a split, or a trained model in this run is already shown
    if st.session_state.get('df') is not None:
        checkpoint()
        show_guide()
        show_steps_panel()
