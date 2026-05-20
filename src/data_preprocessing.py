import pandas as pd
from sklearn.preprocessing import StandardScaler


class DataPreprocessor:

    def __init__(self, file_path):
        self.file_path = file_path
        self.data = None

    def load_data(self):
        """
        Load CSV dataset
        """
        self.data = pd.read_csv(self.file_path)

        print("\nDataset Loaded Successfully")
        print(f"Dataset Shape: {self.data.shape}")

        return self.data

    def display_basic_info(self):
        """
        Display dataset information
        """
        print("\nFirst 5 Rows:")
        print(self.data.head())

        print("\nDataset Information:")
        print(self.data.info())

        print("\nMissing Values:")
        print(self.data.isnull().sum())

    def scale_amount_column(self):
        """
        Scale Amount column
        """
        scaler = StandardScaler()

        self.data['scaled_amount'] = scaler.fit_transform(
            self.data['Amount'].values.reshape(-1, 1)
        )

        self.data.drop(['Amount'], axis=1, inplace=True)

        print("\nAmount Column Scaled Successfully")

        return self.data

    def save_processed_data(self, output_path):
        """
        Save processed dataset
        """
        self.data.to_csv(output_path, index=False)

        print(f"\nProcessed Data Saved At: {output_path}")


if __name__ == "__main__":

    file_path = "../data/creditcard.csv"

    processor = DataPreprocessor(file_path)

    # Load dataset
    data = processor.load_data()

    # Display information
    processor.display_basic_info()

    # Scale amount column
    processed_data = processor.scale_amount_column()

    # Save processed dataset
    processor.save_processed_data(
        "../data/processed_creditcard.csv"
    )