# =============================================================================
# EXPLORATORY DATA ANALYSIS (EDA) PROJECT
# TITANIC DATASET
# =============================================================================

# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Plot Settings
sns.set_style("whitegrid")

# Load Dataset
df = pd.read_csv("dataset/Titanic-Dataset.csv")

print("=" * 80)
print("         EXPLORATORY DATA ANALYSIS (EDA) PROJECT")
print("                    TITANIC DATASET")
print("=" * 80)

print("\n✅ Dataset Loaded Successfully!")

# Display First Five Rows
print("\nFirst Five Rows:")
print(df.head())

# Dataset Shape
print("\nDataset Shape:")
print(df.shape)

# Column Names
print("\nColumn Names:")
print(df.columns.tolist())

# =============================================================================
# DATASET INFORMATION
# =============================================================================

print("\n" + "=" * 80)
print("DATASET INFORMATION")
print("=" * 80)

print("\nDataset Info:")
df.info()

# =============================================================================
# MISSING VALUES
# =============================================================================

print("\n" + "=" * 80)
print("MISSING VALUES")
print("=" * 80)

print(df.isnull().sum())

# =============================================================================
# DUPLICATE VALUES
# =============================================================================

print("\n" + "=" * 80)
print("DUPLICATE VALUES")
print("=" * 80)

duplicates = df.duplicated().sum()
print(f"Total Duplicate Rows: {duplicates}")

# =============================================================================
# DATA TYPES
# =============================================================================

print("\n" + "=" * 80)
print("DATA TYPES")
print("=" * 80)

print(df.dtypes)

# =============================================================================
# STATISTICAL SUMMARY
# =============================================================================

print("\n" + "=" * 80)
print("STATISTICAL SUMMARY")
print("=" * 80)

print(df.describe(include="all"))

# =============================================================================
# UNIVARIATE ANALYSIS
# =============================================================================

print("\n" + "=" * 80)
print("UNIVARIATE ANALYSIS")
print("=" * 80)

# -----------------------------
# Survival Count
# -----------------------------
plt.figure(figsize=(6,4))
sns.countplot(x='Survived', data=df)
plt.title("Survival Count")
plt.savefig("images/survival_count.png")
plt.show()

# -----------------------------
# Gender Distribution
# -----------------------------
plt.figure(figsize=(6,4))
sns.countplot(x='Sex', data=df)
plt.title("Gender Distribution")
plt.savefig("images/gender_distribution.png")
plt.show()

# -----------------------------
# Passenger Class Distribution
# -----------------------------
plt.figure(figsize=(6,4))
sns.countplot(x='Pclass', data=df)
plt.title("Passenger Class Distribution")
plt.savefig("images/passenger_class_distribution.png")
plt.show()

# -----------------------------
# Age Distribution
# -----------------------------
plt.figure(figsize=(8,5))
sns.histplot(df['Age'].dropna(), bins=30, kde=True)
plt.title("Age Distribution")
plt.xlabel("Age")
plt.savefig("images/age_distribution.png")
plt.show()

# -----------------------------
# Fare Distribution
# -----------------------------
plt.figure(figsize=(8,5))
sns.histplot(df['Fare'], bins=30, kde=True)
plt.title("Fare Distribution")
plt.xlabel("Fare")
plt.savefig("images/fare_distribution.png")
plt.show()

# -----------------------------
# Age Box Plot
# -----------------------------
plt.figure(figsize=(6,4))
sns.boxplot(y=df['Age'])
plt.title("Age Box Plot")
plt.savefig("images/age_boxplot.png")
plt.show()

# -----------------------------
# Fare Box Plot
# -----------------------------
plt.figure(figsize=(6,4))
sns.boxplot(y=df['Fare'])
plt.title("Fare Box Plot")
plt.savefig("images/fare_boxplot.png")
plt.show()

# =============================================================================
# BIVARIATE ANALYSIS
# =============================================================================

print("\n" + "=" * 80)
print("BIVARIATE ANALYSIS")
print("=" * 80)

# -----------------------------
# Survival by Gender
# -----------------------------
plt.figure(figsize=(6,4))
sns.countplot(x='Sex', hue='Survived', data=df)
plt.title("Survival by Gender")
plt.savefig("images/survival_by_gender.png")
plt.show()

# -----------------------------
# Survival by Passenger Class
# -----------------------------
plt.figure(figsize=(6,4))
sns.countplot(x='Pclass', hue='Survived', data=df)
plt.title("Survival by Passenger Class")
plt.savefig("images/survival_by_class.png")
plt.show()

# -----------------------------
# Age vs Survival
# -----------------------------
plt.figure(figsize=(8,5))
sns.boxplot(x='Survived', y='Age', data=df)
plt.title("Age vs Survival")
plt.savefig("images/age_vs_survival.png")
plt.show()

# -----------------------------
# Fare vs Survival
# -----------------------------
plt.figure(figsize=(8,5))
sns.boxplot(x='Survived', y='Fare', data=df)
plt.title("Fare vs Survival")
plt.savefig("images/fare_vs_survival.png")
plt.show()


# =============================================================================
# CORRELATION ANALYSIS
# =============================================================================

print("\n" + "=" * 80)
print("CORRELATION ANALYSIS")
print("=" * 80)

# Select only numeric columns
numeric_df = df.select_dtypes(include=['number'])

# Correlation Matrix
correlation = numeric_df.corr()

plt.figure(figsize=(10,8))
sns.heatmap(correlation, annot=True, cmap='coolwarm', linewidths=0.5)
plt.title("Correlation Heatmap")
plt.savefig("images/correlation_heatmap.png")
plt.show()



# =============================================================================
# PAIR PLOT
# =============================================================================

sns.pairplot(df[['Survived', 'Pclass', 'Age', 'Fare']].dropna())
plt.savefig("images/pairplot.png")
plt.show()

# =============================================================================
# PROJECT INSIGHTS
# =============================================================================

print("\n" + "=" * 80)
print("KEY INSIGHTS")
print("=" * 80)

print("""
1. Female passengers had a significantly higher survival rate.
2. First-class passengers survived more frequently than other classes.
3. Younger passengers showed slightly better survival chances.
4. Higher ticket fares were associated with increased survival.
5. Passenger class and gender were the strongest influencing factors.
""")

print("=" * 80)
print("EDA PROJECT COMPLETED SUCCESSFULLY!")
print("=" * 80)