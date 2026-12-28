from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, Form, Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

BASE_DIR = Path(__file__).resolve().parent
FEATURES = [
    "sepal length (cm)",
    "sepal width (cm)",
    "petal length (cm)",
    "petal width (cm)",
]
SPECIES = {
    0: "Setosa",
    1: "Versicolor",
    2: "Virginica",
}

MODEL_PATH = BASE_DIR / "iris_pipeline.pkl"
model = joblib.load(MODEL_PATH)
if not hasattr(model, "named_steps") or not hasattr(model.named_steps.get("model"), "classes_"):
    iris = load_iris(as_frame=True)
    train_features, _, train_targets, _ = train_test_split(
        iris.data,
        iris.target,
        test_size=0.2,
        random_state=42,
    )
    model = Pipeline(
        [
            ("scalar", StandardScaler()),
            ("model", LogisticRegression()),
        ]
    )
    model.fit(train_features, train_targets)
    joblib.dump(model, MODEL_PATH)
templates = Jinja2Templates(directory=str(BASE_DIR / "templates"))

app = FastAPI(title="Iris Flower Predictor")
app.mount(
    "/static",
    StaticFiles(directory=str(BASE_DIR / "static")),
    name="static",
)


@app.get("/")
def home(request: Request):
    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "measurements": {
                "sepal_length": 5.1,
                "sepal_width": 3.5,
                "petal_length": 1.4,
                "petal_width": 0.2,
            },
            "prediction": None,
        },
    )


@app.post("/predict")
def predict(
    request: Request,
    sepal_length: float = Form(gt=0),
    sepal_width: float = Form(gt=0),
    petal_length: float = Form(gt=0),
    petal_width: float = Form(gt=0),
):
    measurements = {
        "sepal_length": sepal_length,
        "sepal_width": sepal_width,
        "petal_length": petal_length,
        "petal_width": petal_width,
    }
    input_data = pd.DataFrame(
        [[sepal_length, sepal_width, petal_length, petal_width]],
        columns=FEATURES,
    )
    predicted_class = int(model.predict(input_data)[0])

    return templates.TemplateResponse(
        request=request,
        name="index.html",
        context={
            "measurements": measurements,
            "prediction": SPECIES[predicted_class],
            "flower_image": f"/static/flowers/{SPECIES[predicted_class].lower()}.svg",
        },
    )