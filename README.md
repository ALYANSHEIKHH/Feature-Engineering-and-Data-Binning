# Feature Engineering and Data Binning Using Pandas and Matplotlib

## Overview

This project demonstrates important Data Preprocessing and Feature Engineering techniques used in Machine Learning. The automobile dataset is cleaned by handling missing values, converting data types, and creating categorical groups using data binning.

The project also visualises the distribution of horsepower values using histograms and bar charts to better understand the dataset.

The preprocessing pipeline includes:

* Handling missing values.
* Mean Imputation for numerical features.
* Frequency Imputation for categorical features.
* Removing incomplete target values.
* Converting data types.
* Feature Engineering using Data Binning.
* Data Visualisation using Matplotlib.
* Creating categorical features from continuous numerical data.

---

## Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib

---

## Skills Demonstrated

This project demonstrates practical experience with:

* Data Cleaning
* Missing Value Handling
* Mean Imputation
* Frequency Imputation
* Data Type Conversion
* Feature Engineering
* Data Binning
* Histograms
* Bar Charts
* Data Visualisation
* Preparing Data for Machine Learning Models

---

## Project Workflow

```text
Load Dataset
      ↓
Replace '?' with NaN
      ↓
Handle Missing Values
      ↓
Fill Numerical Values using Mean
      ↓
Fill Categorical Values using Frequency
      ↓
Remove Missing Target Values
      ↓
Convert Data Types
      ↓
Visualise Horsepower Distribution
      ↓
Perform Data Binning
      ↓
Create Horsepower Categories
      ↓
Visualise Binned Data
      ↓
Export Features for Machine Learning
```

---

## Step 1: Load the Dataset

The dataset is loaded using Pandas.

```python
df = pd.read_csv(
    "car_dataset.data",
    names=headers
)
```

The dataset contains automobile specifications such as:

* Horsepower
* Engine Size
* Fuel Type
* Number of Doors
* Peak RPM
* Price
* Highway MPG
* City MPG

These features are commonly used for Machine Learning prediction tasks.

---

## Step 2: Handle Missing Values

Some observations contain:

```text
?
```

which represents missing values.

They are replaced with:

```python
df.replace(
    "?",
    np.nan,
    inplace=True
)
```

After preprocessing:

```text
?
      ↓
   NaN
      ↓
Recognised by Pandas
      ↓
Ready for Imputation
```

---

## Step 3: Mean Imputation

The following numerical columns contain missing values:

```text
normalized-losses
stroke
bore
horsepower
peak-rpm
```

Missing values are replaced using their respective column means.

Example:

```python
avg_power = (
    df["horsepower"]
    .astype(float)
    .mean()
)

df["horsepower"] = (
    df["horsepower"]
    .replace(
        np.nan,
        avg_power
    )
)
```

### Why Mean Imputation?

Mean Imputation:

* Preserves most of the dataset.
* Prevents unnecessary row deletion.
* Is widely used during data preprocessing.
* Produces cleaner datasets for Machine Learning models.

---

## Step 4: Frequency Imputation

The column:

```text
num-of-doors
```

contains missing values.

The most frequently occurring value is determined using:

```python
df["num-of-doors"]\
.value_counts()\
.idxmax()
```

Output:

```text
four
```

Missing values are replaced using:

```python
df["num-of-doors"] = (
    df["num-of-doors"]
    .replace(
        np.nan,
        "four"
    )
)
```

### Why Frequency Imputation?

Because:

* The feature is categorical.
* Mean values cannot be calculated for strings.
* The most common value usually provides the best replacement.

---

## Step 5: Remove Missing Target Values

The target variable is:

```text
price
```

Rows without prices are removed.

```python
df.dropna(
    subset=["price"],
    axis=0,
    inplace=True
)
```

Missing target values cannot be used during Machine Learning model training.

---

## Step 6: Reset DataFrame Indexes

After deleting rows, indexes become inconsistent.

```python
df.reset_index(
    drop=True,
    inplace=True
)
```

Example:

```text
Before

0
1
2
7
9
15

↓

After

0
1
2
3
4
5
```

This creates a clean and sequential DataFrame.

---

## Step 7: Convert Data Types

The following columns are converted into floating-point values.

```python
ls = [
    "normalized-losses",
    "stroke",
    "bore",
    "horsepower",
    "peak-rpm",
    "price"
]

df[ls] = (
    df[ls]
    .astype(float)
)
```

### Why Convert Data Types?

Machine Learning models require numerical values.

Converting data types allows us to:

* Perform mathematical operations.
* Generate visualisations.
* Calculate statistical measures.
* Apply feature engineering techniques.

---

## Step 8: Verify Missing Values

```python
print(
    df.isnull().sum()
)
```

Dataset information is displayed using:

```python
df.info()
```

This helps verify:

* Data types
* Remaining missing values
* Number of observations
* Memory usage

---

## Step 9: Visualise Horsepower Distribution

A histogram is used to visualise the distribution of horsepower values.

```python
plt.hist(
    df["horsepower"]
)

plt.xlabel(
    "HorsePower-Values"
)

plt.ylabel(
    "Frequency-Count"
)

plt.show()

```

### Why Use Histograms?

Histograms help us:

* Understand data distribution.
* Identify skewed data.
* Detect unusual observations.
* Prepare data for feature engineering.

---

## Step 10: Create Bins Using NumPy

The dataset is divided into three equal intervals using:

```python
set = np.linspace(
    min(df["horsepower"]),
    max(df["horsepower"]),
    4
)
```

### What Does `linspace()` Do?

```text
Minimum Value
       ↓
       48
       ↓
Creates Equal Intervals
       ↓
      100
       ↓
      150
       ↓
      288
       ↓
Maximum Value
```

Since four boundary values are created:

```text
48 ---- 100 ---- 150 ---- 288
```

we obtain:

```text
Low
Medium
High
```

which creates three bins.

---

## Step 11: Create Horsepower Categories

Category labels are defined as:

```python
group_names = [
    "Low",
    "Medium",
    "High"
]
```

The numerical values are converted into categorical values using:

```python
df["horsepower_binned"] = (
    pd.cut(
        df["horsepower"],
        set,
        labels=group_names,
        include_lowest=True
    )
)
```

### Example

```text
Horsepower

55
78
110
135
250

↓

Horsepower Categories

Low
Low
Medium
Medium
High
```

### Why Perform Data Binning?

Data Binning helps us:

* Simplify numerical data.
* Improve interpretability.
* Create meaningful categories.
* Perform feature engineering.
* Improve Machine Learning workflows.

---

## Step 12: Count Category Frequencies

The number of observations in each category is calculated using:

```python
df[
    "horsepower_binned"
].value_counts()
```

Example:

```text
Low        90
Medium     65
High       42
```

This provides insights into how horsepower values are distributed across the dataset.

---

## Step 13: Visualise Binned Data

A bar chart is used to visualise the categorical distribution.

```python
plt.bar(
    group_names,
    df["horsepower_binned"]
    .value_counts(),
    color="m"
)

plt.xlabel(
    "HorsePower",
    color="c"
)

plt.ylabel(
    "Count",
    color="hotpink"
)

plt.show()
```


### Why Use Bar Charts?

Bar charts help us:

* Compare categories.
* Understand frequency distributions.
* Analyse feature engineering results.
* Present data more effectively.

---

## Missing Value Handling Summary

| Column            | Technique Used       |
| ----------------- | -------------------- |
| normalized-losses | Mean Imputation      |
| stroke            | Mean Imputation      |
| bore              | Mean Imputation      |
| horsepower        | Mean Imputation      |
| peak-rpm          | Mean Imputation      |
| num-of-doors      | Frequency Imputation |
| price             | Row Removal          |

---

## Feature Engineering Techniques Used

This project implements:

* Mean Imputation
* Frequency Imputation
* Data Type Conversion
* Histogram Visualisation
* Data Binning
* Feature Engineering
* Category Creation
* Frequency Analysis
* Bar Chart Visualisation

---

## Learning Outcomes

By completing this project, I learned:

* How to handle missing values in real-world datasets.
* How to perform Mean and Frequency Imputation.
* How to convert feature data types.
* How histograms represent data distributions.
* How to create bins using NumPy's `linspace()`.
* How to convert numerical values into categorical features using `pd.cut()`.
* How Feature Engineering improves Machine Learning datasets.
* How to visualise preprocessing results using Matplotlib.

---

## Conclusion

This project demonstrates the complete preprocessing workflow for transforming raw numerical data into meaningful categorical features. Missing values are handled appropriately, data types are converted for analysis, and horsepower values are grouped into interpretable categories through data binning. The resulting dataset is cleaner, more informative, and better prepared for exploratory analysis and Machine Learning applications.
