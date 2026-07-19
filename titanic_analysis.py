import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Load dataset
#Task-1-Load the dataset and inspect its structure.
df = pd.read_csv("data/train.csv")

# Inspect dataset
print(df.head())
print(df.shape)
print(df.info())

#Task-2-Identify data types, missing values, and duplicate records.

# Display data types
print(df.dtypes)

# Count missing values
print(df.isnull().sum())

# Count duplicate records
print(df.duplicated().sum())

#Task-3-3Clean the dataset by handling missing values and removing unnecessary columns where

# Display missing values before cleaning
print("\nMissing Values Before Cleaning")
print(df.isnull().sum())

# Fill missing Age values with the median
df["Age"] = df["Age"].fillna(df["Age"].median())

# Fill missing Embarked values with the mode
df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])

# Fill missing Fare values with the median (good practice)
df["Fare"] = df["Fare"].fillna(df["Fare"].median())

# Remove Cabin column due to many missing values
df.drop(columns=["Cabin"], inplace=True)

# Verify missing values after cleaning
print("\nMissing Values After Cleaning")
print(df.isnull().sum())

# Display remaining columns
print("\nColumns After Cleaning")
print(df.columns)

# Task-4-Generate descriptive statistics for numerical columns

# Display descriptive statistics for all numerical columns
print("\nDescriptive Statistics")
print(df.describe())

# Display statistics for Age
print("\nAge Statistics")
print(df["Age"].describe())

# Display statistics for Fare
print("\nFare Statistics")
print(df["Fare"].describe())

# Individual statistics
print("\nAverage Age:", df["Age"].mean())
print("Median Age:", df["Age"].median())
print("Youngest Passenger:", df["Age"].min())
print("Oldest Passenger:", df["Age"].max())

print("\nAverage Fare:", df["Fare"].mean())
print("Lowest Fare:", df["Fare"].min())
print("Highest Fare:", df["Fare"].max())

#Task-5-Analyze categorical columns

# Gender Distribution
print("\nGender Distribution")
print(df["Sex"].value_counts())

# Embarked Distribution
print("\nEmbarked Distribution")
print(df["Embarked"].value_counts())

# Passenger Class Distribution
print("\nPassenger Class Distribution")
print(df["Pclass"].value_counts())

# Survival Distribution
print("\nSurvival Distribution")
print(df["Survived"].value_counts())

#Task-6-Perform array-based numerical analysis using NumPy

# Convert Age column to NumPy array
age_array = df["Age"].to_numpy()

print("\nAge Array")
print(age_array)

print("\nType of Age Array")
print(type(age_array))

# Convert Fare column to NumPy array
fare_array = df["Fare"].to_numpy()

print("\nFare Array")
print(fare_array)

print("\nType of Fare Array")
print(type(fare_array))

# NumPy Operations on Age
print("\nAge Analysis using NumPy")
print("Total Age:", np.sum(age_array))
print("Average Age:", np.mean(age_array))
print("Minimum Age:", np.min(age_array))
print("Maximum Age:", np.max(age_array))

# NumPy Operations on Fare
print("\nFare Analysis using NumPy")
print("Total Fare:", np.sum(fare_array))
print("Average Fare:", np.mean(fare_array))
print("Minimum Fare:", np.min(fare_array))
print("Maximum Fare:", np.max(fare_array))

# Task-7-Calculate statistical measures

# Age Statistics
print("\nAge Statistics")
print("Mean:", np.mean(age_array))
print("Median:", np.median(age_array))
print("Minimum:", np.min(age_array))
print("Maximum:", np.max(age_array))
print("Standard Deviation:", np.std(age_array))
print("Variance:", np.var(age_array))

# Fare Statistics
print("\nFare Statistics")
print("Mean:", np.mean(fare_array))
print("Median:", np.median(fare_array))
print("Minimum:", np.min(fare_array))
print("Maximum:", np.max(fare_array))
print("Standard Deviation:", np.std(fare_array))
print("Variance:", np.var(fare_array))

# Task-8-Identify passengers above and below average fare

average_fare = df["Fare"].mean()

print("Average Fare:", average_fare)

above_average = df[df["Fare"] > average_fare]
below_average = df[df["Fare"] < average_fare]

print("\nPassengers Above Average Fare")
print(above_average[["PassengerId", "Name", "Fare"]])

print("\nPassengers Below Average Fare")
print(below_average[["PassengerId", "Name", "Fare"]])

print("\nNumber of Passengers Above Average Fare:", len(above_average))
print("Number of Passengers Below Average Fare:", len(below_average))

# Task-9-Normalize one numerical feature

df["Age_Normalized"] = (
    (df["Age"] - df["Age"].min())
    /
    (df["Age"].max() - df["Age"].min())
)

print("\nOriginal Age and Normalized Age")

print(df[["Age", "Age_Normalized"]].head(10))


# ==========================================================
# Task-10: Filter data using multiple conditions
# ==========================================================

print("\n========== Task 10 : Filtering ==========")

# Female passengers in First Class who survived
filtered_passengers = df[
    (df["Sex"] == "female") &
    (df["Pclass"] == 1) &
    (df["Survived"] == 1)
]

print("\nFemale First Class Passengers Who Survived")

print(filtered_passengers[
    [
        "PassengerId",
        "Name",
        "Sex",
        "Pclass",
        "Survived",
        "Fare"
    ]
])

# Male passengers older than 50
print("\nMale Passengers Older Than 50")

print(df[
    (df["Sex"] == "male") &
    (df["Age"] > 50)
][
    [
        "PassengerId",
        "Name",
        "Age",
        "Fare"
    ]
])


# ==========================================================
# Task-11: Sort records based on different numerical columns
# ==========================================================

print("\n========== Task 11 : Sorting ==========")

print("\nTop 10 Youngest Passengers")

print(
    df.sort_values(by="Age")
    .head(10)
)

print("\nTop 10 Highest Fare Passengers")

print(
    df.sort_values(by="Fare", ascending=False)
    .head(10)
)

print("\nPassengers Sorted by Passenger Class")

print(
    df.sort_values(by="Pclass")
    .head(10)
)


# ==========================================================
# Task-12: Group data by passenger class and gender
# ==========================================================

print("\n========== Task 12 : GroupBy ==========")

print("\nAverage Fare by Passenger Class")

print(
    df.groupby("Pclass")["Fare"].mean()
)

print("\nAverage Age by Passenger Class")

print(
    df.groupby("Pclass")["Age"].mean()
)

print("\nAverage Fare by Passenger Class and Gender")

print(
    df.groupby(["Pclass", "Sex"])["Fare"].mean()
)

print("\nAverage Age by Passenger Class and Gender")

print(
    df.groupby(["Pclass", "Sex"])["Age"].mean()
)

print("\nPassenger Count by Passenger Class and Gender")

print(
    df.groupby(["Pclass", "Sex"]).size()
)

# ==========================================================
# Task-13: Create pivot tables to compare passenger attributes
# ==========================================================

print("\n========== Task 13 : Pivot Tables ==========")

# Average Fare by Passenger Class and Gender
pivot_fare = pd.pivot_table(
    df,
    values="Fare",
    index="Pclass",
    columns="Sex",
    aggfunc="mean"
)

print("\nAverage Fare by Passenger Class and Gender")
print(pivot_fare)

# Average Age by Passenger Class and Gender
pivot_age = pd.pivot_table(
    df,
    values="Age",
    index="Pclass",
    columns="Sex",
    aggfunc="mean"
)

print("\nAverage Age by Passenger Class and Gender")
print(pivot_age)


# ==========================================================
# Task-14: Create new features such as family size
# and travel status
# ==========================================================

print("\n========== Task 14 : Feature Engineering ==========")

# Family Size
df["FamilySize"] = df["SibSp"] + df["Parch"] + 1

# Travel Status
df["TravelStatus"] = np.where(
    df["FamilySize"] == 1,
    "Alone",
    "With Family"
)

print("\nNew Features")

print(
    df[
        [
            "PassengerId",
            "FamilySize",
            "TravelStatus"
        ]
    ].head(10)
)


# ==========================================================
# Task-15: Find the oldest, youngest,
# and average-aged passengers
# ==========================================================

print("\n========== Task 15 : Passenger Age ==========")

print("\nOldest Passenger")

print(
    df.loc[
        df["Age"].idxmax(),
        ["PassengerId", "Name", "Age"]
    ]
)

print("\nYoungest Passenger")

print(
    df.loc[
        df["Age"].idxmin(),
        ["PassengerId", "Name", "Age"]
    ]
)

print("\nAverage Age")

print(df["Age"].mean())


# ==========================================================
# Task-16: Compare survival statistics
# ==========================================================

print("\n========== Task 16 : Survival Statistics ==========")

print("\nOverall Survival Count")

print(df["Survived"].value_counts())

print("\nSurvival by Gender")

print(
    df.groupby("Sex")["Survived"].mean()
)

print("\nSurvival by Passenger Class")

print(
    df.groupby("Pclass")["Survived"].mean()
)

print("\nSurvival by Embarked")

print(
    df.groupby("Embarked")["Survived"].mean()
)


# ==========================================================
# Task-17: Visualize age distribution using histogram
# ==========================================================

print("\n========== Task 17 : Histogram ==========")

plt.figure(figsize=(8,5))

plt.hist(
    df["Age"],
    bins=20,
    edgecolor="black"
)

plt.title("Age Distribution")

plt.xlabel("Age")

plt.ylabel("Number of Passengers")

plt.grid(True)
plt.savefig("output/age_distribution_histogram.png")
plt.show()


# ==========================================================
# Task-18: Visualize passenger class distribution
# using bar chart
# ==========================================================

print("\n========== Task 18 : Passenger Class Distribution ==========")

class_counts = df["Pclass"].value_counts().sort_index()

plt.figure(figsize=(6,5))

plt.bar(
    class_counts.index.astype(str),
    class_counts.values
)

plt.title("Passenger Class Distribution")

plt.xlabel("Passenger Class")

plt.ylabel("Number of Passengers")
plt.savefig("output/passenger_class_distribution.png")

plt.show()

# ==========================================================
# Task-19: Visualize gender distribution using pie chart
# ==========================================================

print("\n========== Task 19 : Gender Distribution ==========")

gender_counts = df["Sex"].value_counts()

plt.figure(figsize=(6,6))

plt.pie(
    gender_counts,
    labels=gender_counts.index,
    autopct="%1.1f%%",
    startangle=90
)

plt.title("Gender Distribution")
plt.savefig("output/gender_distribution_pie.png")

plt.show()


# ==========================================================
# Task-20: Visualize age versus fare using scatter plot
# ==========================================================

print("\n========== Task 20 : Age vs Fare ==========")

plt.figure(figsize=(8,5))

plt.scatter(
    df["Age"],
    df["Fare"],
    alpha=0.6
)

plt.title("Age vs Fare")

plt.xlabel("Age")

plt.ylabel("Fare")

plt.grid(True)
plt.savefig("output/age_vs_fare_scatter.png")

plt.show()


# ==========================================================
# Task-21: Visualize fare distribution across passenger
# classes using box plot
# ==========================================================

print("\n========== Task 21 : Box Plot ==========")

fare_class = [
    df[df["Pclass"] == 1]["Fare"],
    df[df["Pclass"] == 2]["Fare"],
    df[df["Pclass"] == 3]["Fare"]
]

plt.figure(figsize=(8,5))

plt.boxplot(
    fare_class,
    labels=["Class 1", "Class 2", "Class 3"]
)

plt.title("Fare Distribution by Passenger Class")

plt.xlabel("Passenger Class")

plt.ylabel("Fare")
plt.savefig("output/fare_distribution_boxplot.png")

plt.show()


# ==========================================================
# Task-22: Visualize survival counts using bar chart
# ==========================================================

print("\n========== Task 22 : Survival Count ==========")

survival_counts = df["Survived"].value_counts()

plt.figure(figsize=(6,5))

plt.bar(
    ["Did Not Survive", "Survived"],
    survival_counts.values
)

plt.title("Survival Count")

plt.ylabel("Number of Passengers")
plt.savefig("output/survival_count_bar_chart.png")

plt.show()


# ==========================================================
# Task-23: Compare average fare by passenger class
# ==========================================================

print("\n========== Task 23 : Average Fare ==========")

average_fare = df.groupby("Pclass")["Fare"].mean()

print(average_fare)

plt.figure(figsize=(6,5))

plt.bar(
    average_fare.index.astype(str),
    average_fare.values
)

plt.title("Average Fare by Passenger Class")

plt.xlabel("Passenger Class")

plt.ylabel("Average Fare")
plt.savefig("output/average_fare_by_class.png")

plt.show()


# ==========================================================
# Task-24: Create dashboard combining multiple visualizations
# ==========================================================

print("\n========== Task 24 : Dashboard ==========")

plt.figure(figsize=(12,10))

# Histogram
plt.subplot(2,2,1)
plt.hist(df["Age"], bins=20, edgecolor="black")
plt.title("Age Distribution")

# Bar Chart
plt.subplot(2,2,2)
plt.bar(
    df["Pclass"].value_counts().sort_index().index.astype(str),
    df["Pclass"].value_counts().sort_index().values
)
plt.title("Passenger Class")

# Pie Chart
plt.subplot(2,2,3)
plt.pie(
    gender_counts,
    labels=gender_counts.index,
    autopct="%1.1f%%"
)
plt.title("Gender")

# Scatter Plot
plt.subplot(2,2,4)
plt.scatter(df["Age"], df["Fare"], alpha=0.5)
plt.title("Age vs Fare")
plt.xlabel("Age")
plt.ylabel("Fare")

plt.tight_layout()

# Save dashboard
plt.savefig("output/dashboard.png")

plt.show()


# ==========================================================
# Task-25: Write at least 10 meaningful insights
# ==========================================================

print("\n========== Task 25 : Insights ==========")

insights = [
    "1. Most passengers traveled in Third Class.",
    "2. Male passengers were more than female passengers.",
    "3. Most passengers boarded from Southampton.",
    "4. First Class passengers paid the highest average fare.",
    "5. The average passenger age was around 29 years.",
    "6. The youngest passenger was less than one year old.",
    "7. The oldest passenger was 80 years old.",
    "8. Female passengers had a higher survival rate than male passengers.",
    "9. First Class passengers had a higher survival rate than Third Class passengers.",
    "10. Passengers traveling with family generally had different travel patterns than those traveling alone."
]

for insight in insights:
    print(insight)


# Task-26-Save the cleaned dataset as a new CSV file


df.to_csv("output/cleaned_titanic.csv", index=False)

print("Cleaned dataset saved successfully.")