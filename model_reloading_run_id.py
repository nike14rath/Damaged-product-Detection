import mlflow
import mlflow.tensorflow

# VERY IMPORTANT LINE
mlflow.set_tracking_uri("http://127.0.0.1:5000")

run_id = "d92f57c727714f29834b303b90af7e5f"

model = mlflow.tensorflow.load_model(f"runs:/{run_id}/model")

model.save("my_model.h5")

print("Model loaded successfully")