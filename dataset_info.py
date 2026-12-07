import pandas as pd

df = pd.read_csv("data/set2_employee_attrition.csv")

print("\n--- DATASET SHAPE ---")
print(df.shape)

print("\n--- FIRST FIVE ROWS ---")
print(df.head())

print("\n--- DATA TYPES ---")
print(df.dtypes)

print("\n--- SUMMARY STATISTICS ---")
print(df.describe(include="all").T)

print("\n--- MISSING VALUES ---")
print(df.isnull().sum())

print("\n--- DUPLICATE RECORDS ---")
print(df.duplicated().sum())

print("\n--- ATTRITION DISTRIBUTION ---")
print(df["attrition"].value_counts())
