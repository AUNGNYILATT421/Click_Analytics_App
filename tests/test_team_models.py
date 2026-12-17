# Shared models, clicked through the real app against the fake team storage: save a trained model, then predict with it.
# The signed-in test user is tester@example.com (conftest.py); a teammate is played by calling the storage directly.
import pandas as pd
import pytest
from sklearn.datasets import load_breast_cancer
from streamlit.testing.v1 import AppTest

from conftest import TrainedApp, errors, new_app, split, train
from model_building import model_bytes
from recipe import required_inputs
from team_store import TeamStore

ME, FRIEND, OTHER = "tester@example.com", "friend@example.com", "other@example.com"


@pytest.fixture
def team_id(fake_team_storage: TeamStore) -> str:
    team = fake_team_storage.create_team("Data Club", ME)
    fake_team_storage.add_member(team["id"], ME, FRIEND)
    return team["id"]


def titanic_model_file(at: AppTest) -> bytes:
    # The file the app writes for the shared trained app, without clicking in it (other tests use the same app)
    ss = at.session_state
    schema, recipe, cols = ss["working_data"].input_schema, ss["working_data"].recipe, list(ss["data_split"].parts["Train"].X.columns)
    return model_bytes({"format": "click-analytics-model", "version": 1, "model": ss["trained_run"].model, "problem_type": "Classification",
                        "target": "Survived", "model_columns": cols, "input_schema": schema, "recipe": recipe,
                        "needed_inputs": [c for c in required_inputs(recipe, list(schema), cols) if c != "Survived"]})


def use_model(at: AppTest, model_id: str) -> None:
    at.selectbox(key="use_team_model").select(model_id).run()
    at.button(key="use_team_model_apply").click().run()


def predict(at: AppTest, rows: pd.DataFrame) -> pd.DataFrame:
    at.file_uploader(key="predict_file").upload("rows.csv", rows.to_csv(index=False).encode(), "text/csv").run()
    at.button(key="predict_file_apply").click().run()
    return at.session_state["batch_prediction"]["result"]


def test_a_trained_model_is_saved_and_a_teammate_can_predict_with_it(fake_team_storage: TeamStore, team_id: str) -> None:
    data = load_breast_cancer(as_frame=True).frame
    at = new_app(data)
    assert not [b for b in at.button if b.key == "save_team_model"]      # nothing to save before training
    split(at, "target")
    train(at, "Classification", models=["LightGBM"])
    # Changing the dropdowns after training must not change what the saved model says it predicts
    at.selectbox(key="target").select("mean radius").run()
    at.selectbox(key="problem_type").select("Regression").run()
    at.text_input(key="new_model_name").input("Tumour model").run()
    at.button(key="save_team_model").click().run()
    assert any("Saved the model" in s.value for s in at.success), errors(at)
    [row] = fake_team_storage.models(team_id, FRIEND)
    assert (row["name"], row["target"], row["problem_type"], row["trained_by"]) == ("Tumour model", "target", "Classification", ME)
    assert row["metric"] and 0.5 < row["score"] <= 1

    start = new_app()
    use_model(start, row["id"])
    rows = data.head(30).drop(columns="target")
    result = predict(start, rows)
    assert not errors(start) and result["Problem"].isna().all()
    assert list(result["Prediction"]) == list(at.session_state["trained_run"].model.predict(rows))
    assert start.session_state["working_data"] is None        # no training data was loaded


def test_raw_rows_are_prepared_with_the_saved_steps(fake_team_storage: TeamStore, team_id: str, trained_titanic: TrainedApp) -> None:
    app, raw = trained_titanic
    row = fake_team_storage.save_model(team_id, FRIEND, "Titanic", titanic_model_file(app), "Classification", "Survived", "Accuracy", 0.8)
    at = new_app()
    use_model(at, row["id"])
    rows = raw.drop(columns="Survived").dropna(subset=["Age", "Embarked"]).head(20).reset_index(drop=True)
    rows.loc[0, "Embarked"] = "X"                   # a category the model has never seen
    result = predict(at, rows)
    assert "wasn't in the training data" in result.loc[0, "Problem"] and result.loc[1:, "Problem"].isna().all()


def test_a_removed_member_cant_open_a_model(fake_team_storage: TeamStore, trained_titanic: TrainedApp) -> None:
    team = fake_team_storage.create_team("Their Team", OTHER)
    fake_team_storage.add_member(team["id"], OTHER, ME)
    fake_team_storage.save_model(team["id"], OTHER, "Private", titanic_model_file(trained_titanic[0]), "Classification", "Survived")
    at = new_app()
    assert at.selectbox(key="use_team_model").options
    fake_team_storage.remove_member(team["id"], OTHER, ME)
    at.run()
    assert not [s for s in at.selectbox if s.key == "use_team_model"]
    assert any("not a member" in w.value for w in at.warning)


def test_switching_teams_puts_the_model_away(fake_team_storage: TeamStore, team_id: str, trained_titanic: TrainedApp) -> None:
    second = fake_team_storage.create_team("Second Team", ME)
    data = titanic_model_file(trained_titanic[0])
    for team in (team_id, second["id"]):
        row = fake_team_storage.save_model(team, ME, "Titanic", data, "Classification", "Survived")
    at = new_app()
    at.selectbox(key="team_id").select(second["id"]).run()
    use_model(at, row["id"])
    assert at.file_uploader(key="predict_file")
    at.selectbox(key="team_id").select(team_id).run()
    assert not [f for f in at.file_uploader if f.key == "predict_file"]


def test_a_model_that_cant_be_loaded_is_explained(fake_team_storage: TeamStore, team_id: str) -> None:
    row = fake_team_storage.save_model(team_id, FRIEND, "Broken", b"not a model", "Classification", "Survived")
    at = new_app()
    use_model(at, row["id"])
    assert not at.exception and any("can't be opened" in e.value for e in at.error)


def test_changing_the_dropdowns_after_training_doesnt_change_evaluation_or_prediction(team_id: str) -> None:
    at = new_app(load_breast_cancer(as_frame=True).frame)
    split(at, "target")
    train(at, "Classification", models=["LightGBM"])
    at.selectbox(key="target").select("mean radius").run()
    at.selectbox(key="problem_type").select("Regression").run()
    assert any("the trained model predicts **`target`**" in m.value for m in at.markdown)
    rows = load_breast_cancer(as_frame=True).frame.head(5).drop(columns="target")
    assert "Probability 1" in predict(at, rows).columns         # only classification results have probabilities
    # Evaluation keeps the metrics of the trained model; with "Select" it used to crash and hide the rest of the page
    for choice in ("Regression", "Select"):
        at.selectbox(key="problem_type").select(choice).run()
        assert not errors(at)
        assert "Accuracy" in at.multiselect(key="evaluation_metric").options
        assert any("model's test accuracy drops" in m.value for m in at.markdown)
        assert at.button(key="save_team_model")
    at.multiselect(key="evaluation_metric").set_value(["Accuracy"]).run()
    assert not errors(at) and any("Confusion Matrix" in m.value for m in at.markdown)
    # The split that was made stays in use until Split Data is clicked again; another choice here used to crash the page
    for choice in ("Train, Validation, and Test", "Select"):
        at.selectbox(key="sets").select(choice).run()
        assert not errors(at) and at.button(key="save_team_model")
    assert list(at.session_state["trained_run"].metrics.index) == ["Train", "Test"]


def test_one_row_is_predicted_with_a_team_model(fake_team_storage: TeamStore, team_id: str, trained_titanic: TrainedApp) -> None:
    app, raw = trained_titanic
    data = titanic_model_file(app)
    first, second = (fake_team_storage.save_model(team_id, FRIEND, name, data, "Classification", "Survived") for name in ("A", "B"))
    at = new_app()
    use_model(at, first["id"])
    assert at.button(key="predict_apply").disabled                  # every field has to be filled in first
    ss = app.session_state
    needed = [c for c in required_inputs(ss["working_data"].recipe, list(ss["working_data"].input_schema), list(ss["data_split"].parts["Train"].X.columns)) if c != "Survived"]
    row = raw[needed].dropna().iloc[[0]]
    for col in needed:
        key, value = f"team_input_{first['id']}_{col}", row.iloc[0][col]
        if key in [s.key for s in at.selectbox]:
            at.selectbox(key=key).select(value).run()
        else:
            at.number_input(key=key).set_value(value.item()).run()
    at.button(key="predict_apply").click().run()
    assert not errors(at)
    [shown] = [s.value for s in at.success if "Predicted" in s.value]
    assert not any("Why this prediction" in m.value for m in at.markdown)
    from_file = predict(at, row)                                    # the same row as a file gives the same answer
    assert shown == f"Predicted **`Survived`**: **{from_file.loc[0, 'Prediction']}**"
    use_model(at, second["id"])                                     # another model starts with an empty form
    assert at.button(key="predict_apply").disabled and not errors(at)
