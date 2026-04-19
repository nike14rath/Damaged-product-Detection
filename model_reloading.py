# import mlflow
# from mlflow.artifacts import download_artifacts

# EXPERIMENT_NAME = "MobileNetV2-BinaryClassifier"
# experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)

# runs = mlflow.search_runs(
#     experiment_ids=[experiment.experiment_id],
#     order_by=["start_time DESC"]
# )


# best_run = runs.sort_values("metrics.best_val_accuracy", ascending=False).iloc[0]

# run_id = best_run.run_id
# print("Best run:", run_id)
# print("Best accuracy:", best_run["metrics.best_val_accuracy"])


# model = mlflow.tensorflow.load_model(f"runs:/{run_id}/model")
# model.save("my_model.h5")

# print("Model loaded successfully")



# # train_path = download_artifacts(
# #     run_id=run_id,
# #     artifact_path="train.py"
# # )

# # print("train.py recovered at:", train_path)




import mlflow
import mlflow.tensorflow

EXPERIMENT_NAME = "MobileNetV2-BinaryClassifier"

# ==============================
# Function: Get Best Run
# ==============================
def get_best_run(experiment_name):
    experiment = mlflow.get_experiment_by_name(experiment_name)

    if experiment is None:
        raise ValueError("Experiment not found")

    runs = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id],
        order_by=["start_time DESC"]
    )

    if runs.empty:
        raise ValueError("No runs found")

    best_run = runs.sort_values(
        "metrics.best_val_accuracy",
        ascending=False
    ).iloc[0]

    return best_run.run_id, best_run["metrics.best_val_accuracy"]


# ==============================
# Function: Load Model
# ==============================
def load_model(run_id):
    model_uri = f"runs:/{run_id}/model"
    model = mlflow.tensorflow.load_model(model_uri)
    return model


# ==============================
# MAIN CONTROL
# ==============================
# OPTION 1: Load best model automatically
# USE_BEST_MODEL = True
USE_BEST_MODEL = False

# OPTION 2: Provide run_id manually
MANUAL_RUN_ID = "d92f57c727714f29834b303b90af7e5f"  # change if needed

if USE_BEST_MODEL:
    run_id, acc = get_best_run(EXPERIMENT_NAME)
    print(f"Best run selected: {run_id}")
    print(f"Best accuracy: {acc:.4f}")
else:
    run_id = MANUAL_RUN_ID
    print(f"Manual run selected: {run_id}")

# Load model
model = load_model(run_id)

# Save locally (optional)
model.save("loaded_model.h5")

print("Model loaded successfully")