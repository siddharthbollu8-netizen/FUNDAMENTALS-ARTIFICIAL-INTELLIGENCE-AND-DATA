
import time
import numpy as np
import pandas as pd

# Step 1: Load the Titanic dataset
url = "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"

df = pd.read_csv(url)

print("Step 1: Load the data")
print("Rows and columns:", df.shape)
print(df[["PassengerId", "Sex", "Age", "Pclass", "Fare", "Survived"]].head())


# Step 2: Check missing values
print("\nStep 2: Missing values")
print(df.isnull().sum())


# Step 3: Clean the data
df["Age"] = df["Age"].fillna(df["Age"].mean())
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

df = df.drop(columns=["Cabin"])
df = df.drop_duplicates()

print("\nStep 3: After cleaning")
print("Total missing values:", df.isnull().sum().sum())
print("Rows and columns:", df.shape)


# Step 4: Filter the data
print("\nStep 4: Female passengers who survived")

females = df[(df["Sex"] == "female") & (df["Survived"] == 1)]

print("Count:", len(females))
print(females[["PassengerId", "Age", "Pclass"]].head(3))


# Step 5: Sort the data
print("\nStep 5: Top 5 highest fares")

top_fares = df.sort_values("Fare", ascending=False).head(5)

print(top_fares[["PassengerId", "Pclass", "Fare"]])


# Step 6: Group and aggregate
print("\nStep 6: Survival rate by Sex")

print(df.groupby("Sex")["Survived"].mean().round(2))

print("\nAverage Age and Fare by Pclass")

print(df.groupby("Pclass")[["Age", "Fare"]].mean().round(2))


# Step 7: NumPy vs Python loop
print("\nStep 7: NumPy vs Python loop")

numbers = list(range(1000000))
array = np.arange(1000000)

# Python loop
start = time.perf_counter()

total = 0

for n in numbers:
    total += n * n

loop_time = time.perf_counter() - start

# NumPy calculation
start = time.perf_counter()

numpy_total = np.sum(array * array)

numpy_time = time.perf_counter() - start

print("Loop result :", total)
print("Loop time   :", round(loop_time, 4), "sec")

print("NumPy result:", numpy_total)
print("NumPy time  :", round(numpy_time, 4), "sec")

if numpy_time > 0:
    print("NumPy is about", round(loop_time / numpy_time, 2), "times faster")

# Check whether both results are equal
print("Both results are equal:", total == numpy_total)
