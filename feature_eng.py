import pandas as pd

from load_dataset import df


def feature_engineering(df):

    print("=" * 50)
    print("Before Feature Engineering")
    print(df.shape)


    df["Temperature_Difference"] = (
        df["Process temperature [K]"] -
        df["Air temperature [K]"]
    )


    df["Mechanical_Load"] = (
        df["Torque [Nm]"] *
        df["Rotational speed [rpm]"]
    )


    df["Tool_Wear_Level"] = pd.cut(
        df["Tool wear [min]"],
        bins=[-1,50,150,300],
        labels=[0,1,2]
    )


    # Convert category to integer

    df["Tool_Wear_Level"] = (
        df["Tool_Wear_Level"]
        .astype(int)
    )


    df["Temperature_Ratio"] = (
        df["Process temperature [K]"] /
        df["Air temperature [K]"]
    )


    print("\nAfter Feature Engineering")
    print(df.shape)


    print("\nNew Features:")
    print([
        "Temperature_Difference",
        "Mechanical_Load",
        "Tool_Wear_Level",
        "Temperature_Ratio"
    ])
    return df



if __name__ == "__main__":

    df = feature_engineering(df)
    print("\nDataset Preview")
    print(df.head())