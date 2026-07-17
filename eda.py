from load_dataset import df
import matplotlib.pyplot as plt

'''
print(df.head())
print(df.tail())
print(df.sample(5))'''

import matplotlib.pyplot as plt

'''
failure_counts = df["Machine failure"].value_counts()
ax = failure_counts.plot(kind="bar", figsize=(6,4))
plt.title("Machine Failure Distribution")
plt.xlabel("Machine Failure")
plt.ylabel("Count")

for i, value in enumerate(failure_counts):
    plt.text(i, value + 50, str(value), ha='center', fontsize=10)

plt.show() '''


'''
numerical_columns = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

for column in numerical_columns:

    plt.figure(figsize=(6,4))

    plt.hist(df[column], bins=30)

    plt.title(f"Distribution of {column}")
    plt.xlabel(column)
    plt.ylabel("Frequency")

    plt.show()

import matplotlib.pyplot as plt

numerical_columns = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

for column in numerical_columns:

    plt.figure(figsize=(6,4))

    plt.boxplot(df[column])

    plt.title(f"Box Plot of {column}")
    plt.ylabel(column)

    plt.show()'''

import matplotlib.pyplot as plt
import seaborn as sns

numeric_df = df.select_dtypes(include=["int64", "float64"])
correlation_matrix = numeric_df.corr()
plt.figure(figsize=(10, 8))

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Heatmap")
plt.show()