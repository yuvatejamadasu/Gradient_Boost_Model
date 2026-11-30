"""
================================================================
IRIS INTELLIGENCE | MACHINE LEARNING APPLICATION
================================================================

PROJECT       : Iris Flower Classification
ALGORITHM     : GRADIENT BOOSTING CLASSIFIER
BASE LEARNER  : DECISION TREE
FRAMEWORK     : FLASK

DEVELOPED BY  : M. YUVA TEJA

================================================================
"""


# ==============================================================
# IMPORT LIBRARIES
# ==============================================================

import os
import pickle
import logging

import numpy as np

from datetime import datetime

from flask import (
    Flask,
    render_template,
    request,
    session,
    redirect,
    url_for
)


# ==============================================================
# FLASK CONFIGURATION
# ==============================================================

app = Flask(__name__)

app.secret_key = os.environ.get(
    "FLASK_SECRET_KEY",
    "iris-gradient-boosting-development-secret"
)

app.config["SESSION_COOKIE_HTTPONLY"] = True

app.config["SESSION_COOKIE_SAMESITE"] = "Lax"


# ==============================================================
# LOGGING CONFIGURATION
# ==============================================================

logging.basicConfig(

    level=logging.INFO,

    format="%(asctime)s - %(levelname)s - %(message)s"

)


# ==============================================================
# PROJECT PATH
# ==============================================================

BASE_DIR = os.path.dirname(
    os.path.abspath(__file__)
)


MODEL_PATH = os.path.join(

    BASE_DIR,

    "Gradient_Gecent_Model.pkl"

)


# ==============================================================
# FLOWER CLASS CONFIGURATION
# ==============================================================

FLOWER_NAMES = {

    0: "Iris Setosa",

    1: "Iris Versicolor",

    2: "Iris Virginica"

}


FLOWER_DETAILS = {

    "Iris Setosa": {

        "description": (
            "A distinctive Iris species with relatively "
            "small petals and sepals."
        ),

        "symbol": "✿",

        "color": "#168568"

    },


    "Iris Versicolor": {

        "description": (
            "A medium-sized Iris species with characteristic "
            "petal dimensions."
        ),

        "symbol": "❀",

        "color": "#9870C9"

    },


    "Iris Virginica": {

        "description": (
            "A larger Iris species generally characterized "
            "by comparatively larger petals."
        ),

        "symbol": "✾",

        "color": "#C99A47"

    }

}


# ==============================================================
# DEFAULT INPUT FEATURES
# ==============================================================

DEFAULT_FEATURES = [

    "SepalLengthCm",

    "SepalWidthCm",

    "PetalLengthCm",

    "PetalWidthCm"

]


FEATURE_LABELS = {

    "SepalLengthCm": "Sepal Length",

    "SepalWidthCm": "Sepal Width",

    "PetalLengthCm": "Petal Length",

    "PetalWidthCm": "Petal Width",

    "sepal_length": "Sepal Length",

    "sepal_width": "Sepal Width",

    "petal_length": "Petal Length",

    "petal_width": "Petal Width"

}


# ==============================================================
# LOAD TRAINED MODEL
# ==============================================================

def load_model():

    try:

        if not os.path.exists(MODEL_PATH):

            raise FileNotFoundError(
                "Gradient Boosting model file not found."
            )

        with open(MODEL_PATH, "rb") as file:

            model = pickle.load(file)

        logging.info(
            "Gradient Boosting model loaded successfully."
        )

        return model

    except Exception:

        logging.exception(
            "Unable to load the trained model."
        )

        raise


MODEL = load_model()


# ==============================================================
# GET FEATURE INFORMATION
# ==============================================================

def get_features():

    if hasattr(MODEL, "feature_names_in_"):

        return list(MODEL.feature_names_in_)

    return DEFAULT_FEATURES


# ==============================================================
# FEATURE DISPLAY NAMES
# ==============================================================

def get_feature_label(feature):

    return FEATURE_LABELS.get(

        feature,

        feature.replace("_", " ").replace("Cm", "").title()

    )


# ==============================================================
# GET MODEL INFORMATION
# ==============================================================

def get_model_information():

    return {

        "algorithm": "Gradient Boosting Classifier",

        "base_learner": "Decision Tree",

        "estimators": getattr(
            MODEL,
            "n_estimators",
            "N/A"
        ),

        "learning_rate": getattr(
            MODEL,
            "learning_rate",
            "N/A"
        ),

        "features": getattr(
            MODEL,
            "n_features_in_",
            4
        ),

        "classes": len(MODEL.classes_),

        "criterion": getattr(
            MODEL,
            "criterion",
            "N/A"
        )

    }


# ==============================================================
# FLOWER CLASS NAME
# ==============================================================

def get_flower_name(class_value):

    try:

        return FLOWER_NAMES.get(
            int(class_value),
            str(class_value)
        )

    except (ValueError, TypeError):

        return str(class_value)


# ==============================================================
# DASHBOARD ROUTE
# ==============================================================

@app.route("/", methods=["GET", "POST"])
def index():

    prediction = None

    probabilities = []

    error = None

    input_values = {}

    features = get_features()

    model_information = get_model_information()

    history = session.get(
        "prediction_history",
        []
    )


    # ==========================================================
    # HANDLE PREDICTION REQUEST
    # ==========================================================

    if request.method == "POST":

        try:

            # --------------------------------------------------
            # RECEIVE INPUT VALUES
            # --------------------------------------------------

            values = []

            for feature in features:

                raw_value = request.form.get(
                    feature,
                    ""
                ).strip()

                if not raw_value:

                    raise ValueError(
                        f"Please enter {get_feature_label(feature)}."
                    )

                value = float(raw_value)

                if not np.isfinite(value):

                    raise ValueError(
                        "Please enter valid numerical values."
                    )

                if value <= 0:

                    raise ValueError(
                        "Flower measurements must be greater than zero."
                    )

                values.append(value)

                input_values[feature] = raw_value


            # --------------------------------------------------
            # CONVERT INPUT INTO ARRAY
            # --------------------------------------------------

            input_data = np.array(

                [values],

                dtype=float

            )


            # --------------------------------------------------
            # PREDICTION
            # --------------------------------------------------

            predicted_value = MODEL.predict(
                input_data
            )[0]

            flower_name = get_flower_name(
                predicted_value
            )


            # --------------------------------------------------
            # PREDICTION PROBABILITIES
            # --------------------------------------------------

            probability_values = MODEL.predict_proba(
                input_data
            )[0]


            probabilities = []

            for class_value, probability in zip(

                MODEL.classes_,

                probability_values

            ):

                class_name = get_flower_name(
                    class_value
                )

                probabilities.append({

                    "name": class_name,

                    "percentage": round(
                        float(probability) * 100,
                        2
                    )

                })


            # --------------------------------------------------
            # PREDICTION RESULT
            # --------------------------------------------------

            flower_details = FLOWER_DETAILS.get(

                flower_name,

                {

                    "description": (
                        "Classification completed successfully."
                    ),

                    "symbol": "✿",

                    "color": "#168568"

                }

            )


            prediction = {

                "name": flower_name,

                "description": flower_details["description"],

                "symbol": flower_details["symbol"],

                "color": flower_details["color"]

            }


            # --------------------------------------------------
            # SAVE PREDICTION HISTORY
            # --------------------------------------------------

            history.insert(

                0,

                {

                    "name": flower_name,

                    "time": datetime.now().strftime(
                        "%d %b %Y | %I:%M %p"
                    )

                }

            )

            history = history[:5]

            session["prediction_history"] = history

            session.modified = True


        except ValueError as e:

            error = str(e)


        except Exception:

            logging.exception(
                "Prediction processing failed."
            )

            error = (
                "Prediction failed. Please verify your "
                "input values and try again."
            )


    # ==========================================================
    # RENDER FRONTEND
    # ==============================================================

    return render_template(

        "index.html",

        features=features,

        feature_labels=FEATURE_LABELS,

        get_feature_label=get_feature_label,

        prediction=prediction,

        probabilities=probabilities,

        input_values=input_values,

        error=error,

        history=history,

        model_information=model_information

    )


# ==============================================================
# CLEAR PREDICTION HISTORY
# ==============================================================

@app.route("/clear-history", methods=["POST"])
def clear_history():

    session.pop(
        "prediction_history",
        None
    )

    return redirect(
        url_for("index")
    )


# ==============================================================
# MODEL HEALTH CHECK
# ==============================================================

@app.route("/health")
def health():

    return {

        "application": "Iris Intelligence",

        "status": "Running",

        "algorithm": "Gradient Boosting Classifier",

        "model_loaded": MODEL is not None

    }


# ==============================================================
# APPLICATION EXECUTION
# ==============================================================

if __name__ == "__main__":

    app.run(

        host="127.0.0.1",

        port=5000,

        debug=False

    )