import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

headers = ["symboling","normalized-losses","make","fuel-type","aspiration", "num-of-doors","body-style",
         "drive-wheels","engine-location","wheel-base", "length","width","height","curb-weight","engine-type",
         "num-of-cylinders", "engine-size","fuel-system","bore","stroke","compression-ratio","horsepower",
         "peak-rpm","city-mpg","highway-mpg","price"]

df = pd.read_csv("car_dataset.data", names = headers)


# "normalized-losses": 41 missing data, replace them with mean
# "stroke": 4 missing data, replace them with mean
# "bore": 4 missing data, replace them with mean
# "horsepower": 2 missing data, replace them with mean
# "peak-rpm": 2 missing data, replace them with mean

df.replace("?", np.nan, inplace=True)



avg_norm = df["normalized-losses"].astype(float).mean()

df["normalized-losses"] = df["normalized-losses"].replace(np.nan, avg_norm)


avg_stroke = df["stroke"].astype(float).mean()
df["stroke"] =df["stroke"].replace(np.nan, avg_stroke)

avg_bore = df["bore"].astype(float).mean()
df["bore"] = df["bore"].replace(np.nan, avg_bore)

avg_power = df["horsepower"].astype(float).mean()
df["horsepower"] = df["horsepower"].replace(np.nan, avg_power)

avg_peak = df["peak-rpm"].astype(float).mean()
df["peak-rpm"] = df["peak-rpm"].replace(np.nan, avg_peak)

print(df["num-of-doors"].value_counts().idxmax())

df["num-of-doors"] = df["num-of-doors"].replace(np.nan, "four")

df.dropna(subset=["price"], axis=0, inplace=True)

df.reset_index(drop = True, inplace=True)

ls = ['normalized-losses','stroke','bore','horsepower','peak-rpm','price']
df[ls] = df[ls].astype(float)

print(df.isnull().sum())

print(df.info())

plt.hist(df['horsepower'])
plt.xlabel('HorsePower-Values')
plt.ylabel('Frequency-Count')
plt.show()


set = np.linspace(min(df['horsepower']), max(df['horsepower']), 4)
print(set)

group_names = ["Low","Medium","High"]

df["horsepower_binned"] = pd.cut(df['horsepower'], set,labels= group_names, include_lowest=True)

print(df[["horsepower", "horsepower_binned"]].head(20))

print(df["horsepower_binned"].value_counts())

plt.bar(group_names, df["horsepower_binned"].value_counts(), color = 'm')
plt.xlabel('HorsePower', color = 'c')
plt.ylabel('Count', color = "hotpink")
plt.show()