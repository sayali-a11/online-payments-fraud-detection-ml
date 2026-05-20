import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)


class FraudDetectionModel:

    def __init__(self, file_path):

        self.file_path = file_path
        self.data = None

        self.X_train = None
        self.X_test = None

        self.y_train = None
        self.y_test = None

    def load_dataset(self):

        self.data = pd.read_csv(self.file_path)

        print("\nDataset Loaded Successfully")
        print(f"Dataset Shape: {self.data.shape}")

    def split_dataset(self):

        X = self.data.drop('Class', axis=1)
        y = self.data['Class']

        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42
        )

        print("\nDataset Split Completed")
        print(f"Training Data: {self.X_train.shape}")
        print(f"Testing Data: {self.X_test.shape}")

    def train_logistic_regression(self):

        print("\nTraining Logistic Regression Model...")

        model = LogisticRegression(max_iter=1000)

        model.fit(self.X_train, self.y_train)

        predictions = model.predict(self.X_test)

        accuracy = accuracy_score(self.y_test, predictions)

        print(f"\nLogistic Regression Accuracy: {accuracy:.4f}")

        print("\nClassification Report:")
        print(classification_report(self.y_test, predictions))

        return model, accuracy

    def train_decision_tree(self):

        print("\nTraining Decision Tree Model...")

        model = DecisionTreeClassifier(random_state=42)

        model.fit(self.X_train, self.y_train)

        predictions = model.predict(self.X_test)

        accuracy = accuracy_score(self.y_test, predictions)

        print(f"\nDecision Tree Accuracy: {accuracy:.4f}")

        print("\nClassification Report:")
        print(classification_report(self.y_test, predictions))

        return model, accuracy

    def train_random_forest(self):

        print("\nTraining Random Forest Model...")

        model = RandomForestClassifier(
            n_estimators=100,
            random_state=42
        )

        model.fit(self.X_train, self.y_train)

        predictions = model.predict(self.X_test)

        accuracy = accuracy_score(self.y_test, predictions)

        print(f"\nRandom Forest Accuracy: {accuracy:.4f}")

        print("\nClassification Report:")
        print(classification_report(self.y_test, predictions))

        return model, accuracy

    def save_model(self, model, model_name):

        save_path = f"../models/{model_name}.pkl"

        joblib.dump(model, save_path)

        print(f"\nModel Saved Successfully")
        print(f"Location: {save_path}")


if __name__ == "__main__":

    file_path = "../data/processed_creditcard.csv"

    detector = FraudDetectionModel(file_path)

    # Load Dataset
    detector.load_dataset()

    # Split Dataset
    detector.split_dataset()

    # Train Logistic Regression
    lr_model, lr_accuracy = detector.train_logistic_regression()

    # Train Decision Tree
    dt_model, dt_accuracy = detector.train_decision_tree()

    # Train Random Forest
    rf_model, rf_accuracy = detector.train_random_forest()

    # Select Best Model
    accuracies = {
        "logistic_regression": lr_accuracy,
        "decision_tree": dt_accuracy,
        "random_forest": rf_accuracy
    }

    best_model_name = max(accuracies, key=accuracies.get)

    print(f"\nBest Model: {best_model_name}")

    if best_model_name == "logistic_regression":
        detector.save_model(lr_model, best_model_name)

    elif best_model_name == "decision_tree":
        detector.save_model(dt_model, best_model_name)

    else:
        detector.save_model(rf_model, best_model_name)