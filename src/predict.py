import joblib
import pandas as pd
import numpy as np


class FraudPredictionSystem:

    def __init__(self, model_path):

        self.model_path = model_path
        self.model = None

    def load_model(self):

        self.model = joblib.load(self.model_path)

        print("\nModel Loaded Successfully")

    def get_user_input(self):

        print("\nEnter Transaction Details")

        features = []

        # Total 30 input features
        for i in range(30):

            value = float(
                input(f"Enter value for feature {i + 1}: ")
            )

            features.append(value)

        return np.array(features).reshape(1, -1)

    def predict_transaction(self, transaction_data):

        prediction = self.model.predict(transaction_data)

        if prediction[0] == 1:

            print("\n⚠ FRAUD TRANSACTION DETECTED")

        else:

            print("\n✅ NORMAL TRANSACTION")


if __name__ == "__main__":

    model_path = "../models/random_forest.pkl"

    predictor = FraudPredictionSystem(model_path)

    # Load Model
    predictor.load_model()

    # Take User Input
    transaction = predictor.get_user_input()

    # Convert to DataFrame
    transaction_df = pd.DataFrame(transaction)

    # Predict
    predictor.predict_transaction(transaction_df)