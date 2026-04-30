import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("data.csv")

df = df.drop_duplicates()

num_cols = df.select_dtypes(include=np.number).columns
cat_cols = df.select_dtypes(include='object').columns

df.describe().to_csv("eda_summary_stats.csv")

missing = df.isnull().sum()
missing.to_csv("eda_missing_values.csv")

plt.figure(figsize=(10,6))
sns.heatmap(df.isnull(), cbar=False)
plt.savefig("eda_missing_heatmap.png")
plt.close()

for col in num_cols:
    plt.figure(figsize=(8,5))
    sns.histplot(df[col], kde=True)
    plt.savefig(f"eda_hist_{col}.png")
    plt.close()

for col in num_cols:
    plt.figure(figsize=(8,5))
    sns.boxplot(x=df[col])
    plt.savefig(f"eda_box_{col}.png")
    plt.close()

corr = df[num_cols].corr()
corr.to_csv("eda_correlation_matrix.csv")

plt.figure(figsize=(12,8))
sns.heatmap(corr, annot=True, cmap="coolwarm")
plt.savefig("eda_corr_heatmap.png")
plt.close()

if len(cat_cols) > 0:
    for col in cat_cols:
        plt.figure(figsize=(10,6))
        df[col].value_counts().plot(kind="bar")
        plt.xticks(rotation=45)
        plt.savefig(f"eda_bar_{col}.png")
        plt.close()

if len(cat_cols) > 0 and len(num_cols) > 0:
    for cat in cat_cols:
        for num in num_cols:
            plt.figure(figsize=(10,6))
            sns.boxplot(x=df[cat], y=df[num])
            plt.xticks(rotation=45)
            plt.savefig(f"eda_cat_num_{cat}_{num}.png")
            plt.close()

pair_sample = df.sample(min(500, len(df)))
sns.pairplot(pair_sample[num_cols])
plt.savefig("eda_pairplot.png")
plt.close()

insights = []

for col in num_cols:
    insights.append(f"{col} mean={df[col].mean()} median={df[col].median()} std={df[col].std()}")

for col in num_cols:
    for col2 in num_cols:
        if col != col2:
            val = df[col].corr(df[col2])
            if abs(val) > 0.7:
                insights.append(f"high correlation between {col} and {col2} = {val}")

for col in cat_cols:
    top = df[col].value_counts().idxmax()
    insights.append(f"{col} most frequent={top}")

with open("eda_insights.txt","w") as f:
    for i in insights:
        f.write(i + "\n")
