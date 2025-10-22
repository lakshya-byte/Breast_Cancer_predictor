import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import math
from flask import Flask, render_template, request
import re
import os

# Ensure Flask uses the folder where this file lives as app root
APP_ROOT = os.path.dirname(os.path.abspath(__file__))

app = Flask(__name__,
            template_folder=os.path.join(APP_ROOT, "templates"),
            static_folder=os.path.join(APP_ROOT, "static"))


@app.route("/", methods=["GET"])
def loadPage():
    # debug helper - remove after things work
    # print("Working dir:", os.getcwd())
    # print("App root:", APP_ROOT)
    return render_template("index.html", query="")


@app.route("/predict", methods=["POST"])
def cancerPrediction():
    dataset_url = "https://raw.githubusercontent.com/apogiatzis/breast-cancer-azure-ml-notebook/master/breast-cancer-data.csv"
    df = pd.read_csv(dataset_url)

    # Read and convert inputs to float
    try:
        input_radius = float(request.form["radius_mean"])
        input_texture = float(request.form["texture_mean"])
        input_perimeter = float(request.form["perimeter_mean"])
        input_smoothness = float(request.form["smoothness_mean"])
        input_compactness = float(request.form["compactness_mean"])
    except (KeyError, ValueError) as e:
        # Fallback message if inputs are missing or invalid
        return render_template('index.html', output1="Invalid or missing inputs.", output2=str(e))

    df['diagnosis'] = df['diagnosis'].map({'M': 1, 'B': 0})

    features = ['radius_mean', 'texture_mean', 'perimeter_mean', 'smoothness_mean', 'compactness_mean']

    X = df[features]
    y = df['diagnosis']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)

    model = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42)
    model.fit(X_train, y_train)

    # Build input dataframe in the same feature order
    data = [[input_radius, input_texture, input_perimeter, input_smoothness, input_compactness]]
    new_df = pd.DataFrame(data, columns=features)

    single = model.predict(new_df)
    proba = model.predict_proba(new_df)[:, 1]

    if int(single[0]) == 1:
        output1 = "This patient is diagnosed with Breast Cancer"
        output2 = "Confidence: {:.2f}%".format(float(proba[0]) * 100.0)
    else:
        output1 = "This patient is not diagnosed with Breast Cancer"
        output2 = "Confidence: {:.2f}%".format((1.0 - float(proba[0])) * 100.0)

    return render_template('index.html', output1=output1, output2=output2)

if __name__ == "__main__":
    # run with debug during development
    app.run(debug=True, host="127.0.0.1", port=5000)
