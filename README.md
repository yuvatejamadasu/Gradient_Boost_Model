# Gradient Boosting Classification – Iris Flower Prediction

## Project Overview

This project implements an **Iris Flower Classification** system using the **Gradient Boosting Classifier**, a supervised machine learning classification algorithm.

The project uses Object-Oriented Programming (OOP) concepts to develop the machine learning model. It trains the model using the Iris dataset, evaluates its performance on training and testing data, and saves the trained model using Python Pickle.

A Flask web application is also developed to provide an interactive dashboard where users can enter flower measurements and predict the Iris flower species.

## Algorithm Used

**Gradient Boosting Classifier**

Gradient Boosting is an ensemble machine learning algorithm that combines multiple weak learners to create a strong predictive model.

- Algorithm: Gradient Boosting Classifier
- Base Learner: Decision Tree
- Number of Estimators: 8
- Learning Type: Supervised Learning
- Problem Type: Multi-Class Classification
- Library: Scikit-learn

### Why Gradient Boosting?

- Combines multiple decision trees sequentially.
- Each subsequent tree focuses on correcting errors made by previous trees.
- Can capture complex patterns in the dataset.
- Supports multi-class classification problems.

**Note:** In this project, the Gradient Boosting Classifier uses Decision Trees as its base learners. The implementation does not provide an option to pass different base algorithms.

## Dataset Information

**Dataset Name:** IRIS - IRIS.csv

The Iris dataset contains flower measurements used to classify three different Iris species.

### Input Features

| Feature | Description |
|---|---|
| SepalLengthCm | Sepal length in centimeters |
| SepalWidthCm | Sepal width in centimeters |
| PetalLengthCm | Petal length in centimeters |
| PetalWidthCm | Petal width in centimeters |

### Target Column

The target column is `species`.

The categorical values are converted into numerical values:

| Species | Encoded Value |
|---|---:|
| Iris-setosa | 0 |
| Iris-versicolor | 1 |
| Iris-virginica | 2 |

## Technologies Used

- Python
- NumPy
- Pandas
- Scikit-learn
- Flask
- HTML
- CSS
- JavaScript
- Pickle
- Object-Oriented Programming (OOP)

## Project Structure

```text
Gradient_Boosting_Project/
│
├── app.py
│
├── Gradient_Boosting.py
│
├── IRIS - IRIS.csv
│
├── Gradient_Gecent_Model.pkl
│
├── requirements.txt
│
├── templates/
│   └── index.html
│
└── README.md
```

**File descriptions:**

- `Gradient_Boosting.py` – Contains the OOP implementation of the Gradient Boosting classification algorithm.
- `app.py` – Flask application that loads the trained model and handles predictions.
- `IRIS - IRIS.csv` – Dataset used for training and testing.
- `Gradient_Gecent_Model.pkl` – Saved machine learning model.
- `templates/index.html` – Interactive Iris Intelligence dashboard.
- `requirements.txt` – Contains the required Python libraries.

## Machine Learning Workflow

The project follows these steps:

1. Import the required Python libraries.
2. Load the Iris dataset using Pandas.
3. Convert categorical target values into numerical values.
4. Separate independent and dependent variables.
5. Split the dataset into training and testing data.
6. Create a Gradient Boosting Classifier.
7. Train the model using training data.
8. Predict values using training and testing datasets.
9. Evaluate the model using performance metrics.
10. Save the trained model using Pickle.
11. Load the saved model for predictions.

## Model Training and Evaluation

The dataset is divided using `train_test_split()`.

- Training Data: 80%
- Testing Data: 20%
- Random State: 42

The model performance is evaluated using the following metrics:

### 1. Confusion Matrix

Displays the comparison between actual and predicted class labels.

### 2. Accuracy Score

Measures the percentage of correctly classified predictions.

### 3. Classification Report

Provides:
- Precision
- Recall
- F1-Score
- Support

The training and testing methods separately evaluate the model performance.

## Model Saving and Loading

The trained Gradient Boosting model is saved using Python Pickle.

Model filename:

```text
Gradient_Gecent_Model.pkl
```

The saved model can be loaded again without training the algorithm every time.

A sample prediction is performed using the loaded model.

## Flask Web Application

The project includes an interactive web application developed using Flask.

### Dashboard Features

- Iris flower classification dashboard.
- Four input fields for flower measurements.
- Predict flower species using the trained model.
- Display predicted Iris species.
- Display class probability distribution.
- Generate random flower measurements.
- Maintain recent prediction history.
- Clear prediction history.
- Responsive user interface.

### Prediction Classes

The application predicts one of the following:

1. Iris Setosa
2. Iris Versicolor
3. Iris Virginica

### Flask Routes

| Route | Method | Purpose |
|---|---|---|
| `/` | GET | Display the dashboard |
| `/` | POST | Predict Iris flower species |
| `/clear-history` | POST | Clear prediction history |
| `/health` | GET | Check application status |

## Installation and Execution

### Step 1: Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### Step 2: Navigate to the Project Folder

```bash
cd Gradient_Boosting_Project
```

### Step 3: Create a Virtual Environment

```bash
python -m venv .venv
```

### Step 4: Activate the Virtual Environment

For Windows PowerShell:

```powershell
.venv\Scripts\Activate
```

### Step 5: Install Required Libraries

```bash
pip install -r requirements.txt
```

If you do not have a requirements file, install the libraries using:

```bash
pip install numpy pandas scikit-learn flask
```

### Step 6: Train the Model

Run your OOP training file:

```bash
python Gradient_Boosting.py
```

This executes the training, testing, evaluation, and model-saving methods.

It generates:

```text
Gradient_Gecent_Model.pkl
```

### Step 7: Run the Flask Application

```bash
python app.py
```

### Step 8: Open the Application

Open your browser and visit:

```text
http://127.0.0.1:5000/
```

**Important:** Run the training file first so that the saved model exists before starting the Flask application.

## Sample Prediction

Example input:

```python
[[5.6, 3.6, 7.8, 3.4]]
```

The model predicts the corresponding Iris species based on the four input measurements.

The actual prediction depends on the trained model and the supplied input values.

## Developer Information

**Developed By:** M. Yuva Teja

**Project Name:** Iris Flower Classification

**Algorithm:** Gradient Boosting Classifier

**Base Learner:** Decision Tree

**Project Type:** Machine Learning – Multi-Class Classification

## Future Enhancements

- Deploy the Flask application online.
- Improve model performance through hyperparameter tuning.
- Add more model evaluation visualizations.
- Implement additional classification algorithms for comparison.
- Improve prediction and reporting features.

## License

This project is developed for educational and machine learning practice purposes.