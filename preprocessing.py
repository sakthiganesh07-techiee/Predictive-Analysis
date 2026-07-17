import pandas as pd

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


file_path = "ai4i2020.csv"
df = pd.read_csv(file_path)


def preprocess_data(df):

    print("=" * 50)
    print("Original Dataset Shape")
    print(df.shape)

    remove_columns = [
    "UDI",
    "Product ID",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF"
]
    df = df.drop(
    columns=remove_columns,
    errors="ignore"
    )

    print("\nDataset Shape After Removing Leakage Columns")
    print(df.shape)


    encoder = LabelEncoder()

    df["Type"] = encoder.fit_transform(df["Type"])

    print("\nEncoded Machine Types")
    print(df["Type"].head())


    X = df.drop(columns=["Machine failure"])

    y = df["Machine failure"]


    print("\nFeature Matrix Shape")
    print(X.shape)

    print("\nTarget Shape")
    print(y.shape)



    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )


    print("\nTraining Features Shape :", X_train.shape)
    print("Testing Features Shape  :", X_test.shape)
    print("Training Labels Shape   :", y_train.shape)
    print("Testing Labels Shape    :", y_test.shape)



    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)

    X_test = scaler.transform(X_test)


    print("\nFeature Scaling Completed")


    return (
        X_train,
        X_test,
        y_train,
        y_test,
        scaler,
        encoder
    )



if __name__ == "__main__":

    X_train, X_test, y_train, y_test, scaler, encoder = preprocess_data(df)