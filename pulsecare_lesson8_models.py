"""
PulseCare Health Systems - Lesson 8 Individual Assignment
Baseline predictive models with scikit-learn

Model 1 (classification): Logistic Regression predicts if a patient triggers
an abnormal Heart Rate Alert.
Model 2 (regression): Linear Regression predicts Systolic Blood Pressure.

How to run:
    python pulsecare_lesson8_models.py path/to/your_dataset.csv
If no path is given, the script looks for the file named in DATA_PATH below.
"""

import sys

import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ----------------------------------------------------------------------
# Settings (change the file name here if yours is different)
# ----------------------------------------------------------------------
DATA_PATH = "Synthetic_patient-HealthCare-Monitoring_dataset.csv"
RANDOM_STATE = 42   # keeps the split the same every time I run the code
TEST_SIZE = 0.20    # 80% training, 20% testing

# Column names exactly as they appear in the dataset
ALERT_COL = "Heart Rate Alert"
SPO2 = "SpO2 Level (%)"
TEMP = "Body Temperature (°C)"
SYSTOLIC = "Systolic Blood Pressure (mmHg)"
DIASTOLIC = "Diastolic Blood Pressure (mmHg)"
HEART_RATE = "Heart Rate (bpm)"


# ----------------------------------------------------------------------
# Part 1: load the data and prepare X and y for classification
# ----------------------------------------------------------------------
def load_data(path):
    """Load the CSV file into a Pandas DataFrame."""
    df = pd.read_csv(path)
    print("Loaded", df.shape[0], "rows and", df.shape[1], "columns.")
    return df


def add_target_column(df):
    """Create Target_Alert: 1 if ABNORMAL, 0 if NORMAL."""
    # strip() and upper() protect me from small typing differences in the data
    cleaned = df[ALERT_COL].astype(str).str.strip().str.upper()
    df["Target_Alert"] = (cleaned == "ABNORMAL").astype(int)
    return df


def prepare_classification_data(df):
    """Build X (four vital signs) and y (Target_Alert), then split 80/20."""
    feature_cols = [SPO2, TEMP, SYSTOLIC, DIASTOLIC]

    # Drop rows with missing values in the columns I use, so the models do not fail
    df = df.dropna(subset=feature_cols + ["Target_Alert"])

    X = df[feature_cols]
    y = df["Target_Alert"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    return X_train, X_test, y_train, y_test


# ----------------------------------------------------------------------
# Task 2: scale the features
# ----------------------------------------------------------------------
def scale_features(X_train, X_test):
    """Fit the scaler on the training data only, then transform both sets."""
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)  # learn mean and std from training data
    X_test_scaled = scaler.transform(X_test)        # reuse the same mean and std
    return X_train_scaled, X_test_scaled


# ----------------------------------------------------------------------
# Task 3: Logistic Regression
# ----------------------------------------------------------------------
def train_classifier(X_train_scaled, y_train):
    """Create and train the Logistic Regression model."""
    model = LogisticRegression()
    model.fit(X_train_scaled, y_train)
    return model


def evaluate_classifier(y_test, y_pred_class):
    """Print the accuracy score and the confusion matrix."""
    accuracy = accuracy_score(y_test, y_pred_class)
    matrix = confusion_matrix(y_test, y_pred_class)
    print("Accuracy score:", round(accuracy, 4))
    print("Confusion matrix (rows = actual, columns = predicted):")
    print(matrix)
    return accuracy, matrix


# ----------------------------------------------------------------------
# Task 4: Linear Regression
# ----------------------------------------------------------------------
def prepare_regression_data(df):
    """Build X_reg and y_reg for predicting Systolic Blood Pressure, then split 80/20."""
    reg_feature_cols = [HEART_RATE, DIASTOLIC, TEMP]

    df = df.dropna(subset=reg_feature_cols + [SYSTOLIC])

    X_reg = df[reg_feature_cols]
    y_reg = df[SYSTOLIC]

    return train_test_split(
        X_reg, y_reg, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )


def train_regressor(X_train_reg, y_train_reg):
    """Create and train the Linear Regression model."""
    model = LinearRegression()
    model.fit(X_train_reg, y_train_reg)
    return model


def evaluate_regressor(y_test_reg, y_pred_reg):
    """Print the R-squared score and the Mean Squared Error."""
    r2 = r2_score(y_test_reg, y_pred_reg)
    mse = mean_squared_error(y_test_reg, y_pred_reg)
    print("R-squared (R2) score:", round(r2, 4))
    print("Mean Squared Error (MSE):", round(mse, 4))
    return r2, mse


# ----------------------------------------------------------------------
# Main program
# ----------------------------------------------------------------------
def main(path):
    # Part 1
    df = load_data(path)
    df = add_target_column(df)
    print("\nTarget_Alert counts (0 = NORMAL, 1 = ABNORMAL):")
    print(df["Target_Alert"].value_counts())

    X_train, X_test, y_train, y_test = prepare_classification_data(df)
    print("\nTraining rows:", len(X_train), "| Testing rows:", len(X_test))

    # Task 2
    X_train_scaled, X_test_scaled = scale_features(X_train, X_test)

    # Task 3
    print("\n--- Classification: Logistic Regression ---")
    clf = train_classifier(X_train_scaled, y_train)
    y_pred_class = clf.predict(X_test_scaled)
    evaluate_classifier(y_test, y_pred_class)

    # Task 4
    print("\n--- Regression: Linear Regression ---")
    X_train_reg, X_test_reg, y_train_reg, y_test_reg = prepare_regression_data(df)
    reg = train_regressor(X_train_reg, y_train_reg)
    y_pred_reg = reg.predict(X_test_reg)
    evaluate_regressor(y_test_reg, y_pred_reg)


if __name__ == "__main__":
    # Use the file path typed in the terminal if there is one
    csv_path = sys.argv[1] if len(sys.argv) > 1 else DATA_PATH
    main(csv_path)
