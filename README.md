# Titanic Data Analysis using Python

## Project Overview

This project analyzes the **Titanic - Machine Learning from Disaster** dataset using **Python, NumPy, Pandas, and Matplotlib**. The objective is to perform **Exploratory Data Analysis (EDA)** without using any machine learning algorithms.

The project includes data loading, cleaning, statistical analysis, feature engineering, filtering, grouping, pivot tables, and multiple visualizations to understand passenger characteristics and survival patterns.

---

## Dataset

Dataset: **Titanic - Machine Learning from Disaster**

Source:
https://www.kaggle.com/competitions/titanic/data

Files used:

* `train.csv` (Primary dataset)
* `test.csv` (Not used for analysis)
* `gender_submission.csv` (Not used for analysis)

---

## Technologies Used

* Python 3
* NumPy
* Pandas
* Matplotlib

---

## Project Structure

```text
Titanic_Data_Analysis/
│
├── data/
│   ├── train.csv
│   ├── test.csv
│   └── gender_submission.csv
│
├── output/
│   ├── cleaned_titanic.csv
│   ├── age_distribution_histogram.png
│   ├── passenger_class_distribution.png
│   ├── gender_distribution_pie.png
│   ├── age_vs_fare_scatter.png
│   ├── fare_distribution_boxplot.png
│   ├── survival_count_bar_chart.png
│   ├── average_fare_by_class.png
│   └── titanic_dashboard.png
│
├── titanic_analysis.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Assignment Tasks Completed

* Load the dataset and inspect its structure.
* Identify data types, missing values, and duplicate records.
* Clean the dataset by handling missing values and removing unnecessary columns.
* Generate descriptive statistics for numerical columns.
* Analyze categorical columns and summarize their distributions.
* Perform array-based numerical analysis using NumPy.
* Calculate mean, median, minimum, maximum, standard deviation, and variance.
* Identify passengers above and below the average fare.
* Normalize the Age feature using Min-Max normalization.
* Filter data using multiple conditions.
* Sort records using different numerical columns.
* Group data by passenger class and gender.
* Create pivot tables.
* Perform feature engineering (Family Size and Travel Status).
* Find the oldest, youngest, and average-aged passengers.
* Compare survival statistics.
* Create a histogram.
* Create a bar chart.
* Create a pie chart.
* Create a scatter plot.
* Create a box plot.
* Compare average fare by passenger class.
* Create a dashboard combining multiple visualizations.
* Write meaningful insights.
* Save the cleaned dataset.

---

## Visualizations

The project generates the following visualizations:

* Age Distribution Histogram
* Passenger Class Distribution Bar Chart
* Gender Distribution Pie Chart
* Age vs Fare Scatter Plot
* Fare Distribution by Passenger Class Box Plot
* Survival Count Bar Chart
* Average Fare by Passenger Class
* Titanic Dashboard

All charts are saved in the `output/` folder.

---

## Key Features

* Data Cleaning
* Missing Value Handling
* Descriptive Statistics
* NumPy Numerical Analysis
* Data Filtering
* Sorting
* GroupBy Operations
* Pivot Tables
* Feature Engineering
* Data Visualization
* Dashboard Creation

---

## Key Insights

* Most passengers traveled in Third Class.
* Male passengers outnumbered female passengers.
* Southampton was the most common embarkation port.
* First Class passengers paid the highest average fare.
* The average passenger age was approximately 29 years.
* Female passengers had a higher survival rate than male passengers.
* First Class passengers had a higher survival rate than Third Class passengers.
* The youngest passenger was less than one year old.
* The oldest passenger was 80 years old.
* Family size influenced travel patterns.

---

## How to Run the Project

### 1. Clone the Repository

```bash
git clone <repository-url>
```

### 2. Navigate to the Project Folder

```bash
cd Titanic_Data_Analysis
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Program

```bash
python titanic_analysis.py
```

---

## Output

After execution, the following files will be generated in the `output/` directory:

* Cleaned Titanic Dataset (`cleaned_titanic.csv`)
* All visualization images (`.png`)
* Dashboard image (`titanic_dashboard.png`)

---

## Author

AILA REDDEMMA
