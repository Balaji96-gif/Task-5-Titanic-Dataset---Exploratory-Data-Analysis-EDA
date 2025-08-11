import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import missingno as msno
import os

# Settings
sns.set_theme(style="whitegrid")
os.makedirs("outputs", exist_ok=True)

# Load the dataset
df = pd.read_csv(r"D:\Elevate Labs\PythonProject\data\titanic_EDA-Task5\train.csv")


# Quick look
print("\n--- Shape ---")
print(df.shape)
print("\n--- First rows ---")
print(df.head())

# Info
print("\n--- Info ---")
print(df.info())

# Stats
print("\n--- Describe ---")
print(df.describe(include="all").T)

# Missing values
print("\n--- Missing Values ---")
print(df.isnull().sum())
msno.bar(df)
plt.savefig("outputs/missing_values.png")
plt.close()

# Histograms for numeric columns
num_cols = df.select_dtypes(include=["int64", "float64"]).columns
for col in num_cols:
    plt.figure(figsize=(6, 4))
    sns.histplot(df[col].dropna(), kde=True)
    plt.title(f"Distribution of {col}")
    plt.savefig(f"outputs/hist_{col}.png")
    plt.close()

# Boxplots for numeric vs Survived
if "Survived" in df.columns:
    for col in num_cols:
        if col != "Survived":
            plt.figure(figsize=(6, 4))
            sns.boxplot(x="Survived", y=col, data=df)
            plt.title(f"{col} by Survival")
            plt.savefig(f"outputs/box_{col}.png")
            plt.close()

# Correlation heatmap
plt.figure(figsize=(8, 6))
sns.heatmap(df[num_cols].corr(), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.savefig("outputs/correlation_heatmap.png")
plt.close()

print("EDA completed. Check the 'outputs' folder for plots.")

import matplotlib.pyplot as plt
import seaborn as sns
import os

# Create outputs folder if not exists
os.makedirs("outputs", exist_ok=True)

# 1. Correlation heatmap
plt.figure(figsize=(10, 6))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm")
plt.title("Correlation Heatmap")
plt.savefig("outputs/correlation_heatmap.png")
plt.close()

# 2. Survival count by gender
plt.figure(figsize=(6, 4))
sns.countplot(x="Sex", hue="Survived", data=df, palette="Set2")
plt.title("Survival Count by Gender")
plt.savefig("outputs/survival_by_gender.png")
plt.close()

# 3. Survival rate by passenger class
plt.figure(figsize=(6, 4))
sns.countplot(x="Pclass", hue="Survived", data=df, palette="Set1")
plt.title("Survival Count by Passenger Class")
plt.savefig("outputs/survival_by_class.png")
plt.close()

# 4. Age distribution by survival
plt.figure(figsize=(8, 5))
sns.histplot(data=df, x="Age", hue="Survived", multiple="stack", palette="coolwarm", bins=30)
plt.title("Age Distribution by Survival")
plt.savefig("outputs/age_distribution_by_survival.png")
plt.close()


