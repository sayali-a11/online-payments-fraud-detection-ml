import pandas as pd
import matplotlib.pyplot as plt


class DataVisualization:

    def __init__(self, file_path):
        self.file_path = file_path
        self.data = None

    def load_data(self):

        self.data = pd.read_csv(self.file_path)

        print("\nProcessed Dataset Loaded Successfully")
        print(f"Dataset Shape: {self.data.shape}")

    def fraud_vs_normal_transactions(self):

        fraud_count = self.data['Class'].value_counts()

        plt.figure(figsize=(6, 5))

        plt.bar(
            ['Normal', 'Fraud'],
            fraud_count,
        )

        plt.title("Fraud vs Normal Transactions")
        plt.xlabel("Transaction Type")
        plt.ylabel("Count")

        plt.show()

    def transaction_amount_distribution(self):

        plt.figure(figsize=(10, 5))

        plt.hist(
            self.data['scaled_amount'],
            bins=30
        )

        plt.title("Transaction Amount Distribution")
        plt.xlabel("Scaled Amount")
        plt.ylabel("Frequency")

        plt.show()

    def fraud_percentage(self):

        fraud_cases = self.data['Class'].sum()

        total_cases = len(self.data)

        percentage = (fraud_cases / total_cases) * 100

        print(f"\nFraud Transaction Percentage: {percentage:.4f}%")


if __name__ == "__main__":

    file_path = "../data/processed_creditcard.csv"

    visualizer = DataVisualization(file_path)

    # Load Dataset
    visualizer.load_data()

    # Fraud vs Normal Graph
    visualizer.fraud_vs_normal_transactions()

    # Transaction Distribution Graph
    visualizer.transaction_amount_distribution()

    # Fraud Percentage
    visualizer.fraud_percentage()