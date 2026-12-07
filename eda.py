import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("data/set2_employee_attrition.csv")

sns.set_theme(style="whitegrid")

# Plot 1: Attrition distribution
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="attrition")
plt.title("Employee Attrition Distribution")
plt.xlabel("Attrition")
plt.ylabel("Number of Employees")
plt.tight_layout()
plt.savefig("reports/attrition_distribution.png")
plt.show()

# Plot 2: Overtime vs Attrition
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="overtime", hue="attrition")
plt.title("Overtime vs Employee Attrition")
plt.xlabel("Overtime")
plt.ylabel("Number of Employees")
plt.tight_layout()
plt.savefig("reports/overtime_vs_attrition.png")
plt.show()

print("EDA completed. Charts saved in reports/")
