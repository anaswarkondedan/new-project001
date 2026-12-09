import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


df=pd.read_csv('dummy.csv')




print(df.head(10))

print(df.shape)

print(df.info())

print(df.isnull().sum())

print(df.duplicated().sum())

print(df.tail())


print("\nMissing Values:")
print(df.isnull().sum())

print("\nMissing Percentage:")
print((df.isnull().sum() / len(df)) * 100)



df['Age']= df['Age'].fillna(df['Age'].mean())




df["Age"] = df["Age"].fillna(df["Age"].mean())

# Median imputation
df["Study_Hours"] = df["Study_Hours"].fillna(df["Study_Hours"].mean())

df["Attendance"] = df["Attendance"].fillna(df["Attendance"].median())

df["Previous_Score"] = df["Previous_Score"].fillna(df["Previous_Score"].median())

df["Assignment_Score"] = df["Assignment_Score"].fillna(df["Assignment_Score"].median())

df["Final_Score"] = df["Final_Score"].fillna(df["Final_Score"].median())

df["Gender"] = df["Gender"].fillna(df["Gender"].mode()[0])

df.to_csv("cleaned_dataset.csv")   


plt.figure(figsize=(6,4))
plt.hist(df['Age'],bins=10,edgecolor="black")
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Number of students")

plt.show()



plt.figure(figsize=(6,4))
plt.hist(df["Final_Score"],bins=10,edgecolor="black")
plt.title("final score distribution")
plt.xlabel("final score")
plt.ylabel("number of students")
plt.show()


plt.figure(figsize=(6,4))
plt.boxplot(x=df["Study_Hours"])
plt.title("sttudy hour prr")
plt.xlabel("study hour")
plt.show()

plt.figure(figsize=(6,4))
sns.countplot(x="Gender", data=df)
plt.title("Gender distribution")
plt.xlabel("gender")
plt.ylabel("number of students")
plt.show()
 
plt.figure(figsize=(6,4))

sns.countplot(x="Learning_Method", data=df)

plt.title("Learning Method Distribution")
plt.xlabel("Learning Method")
plt.ylabel("Number of Students")

plt.show()

plt.figure(figsize=(6,4))

sns.scatterplot(
    x="Study_Hours",
    y="Final_Score",
    data=df
)

plt.title("Study Hours vs Final Score")
plt.xlabel("Study Hours")
# plt.ylabel("Final Score")

plt.show()

plt.figure(figsize=(10,7))

numeric_df = df.select_dtypes(include="number")

correlation = numeric_df.corr()

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    fmt=".2f"
)

plt.title("Correlation Heatmap")

plt.show()


# Independent Variables (X)
X = df[[
    "Gender",
    "Age",
    "Study_Hours",
    "Attendance",
    "Previous_Score",
    "Assignment_Score",
    "Internet_Access",
    "Learning_Method",
    "Parental_Education"
]]

# Dependent Variable (y)
Y = df["Final_Score"]



print("Independent Variables (X):")
print(X.head())

print("\nDependent Variable (Y):")
print(Y.head())


print("X shape:", X.shape)
print("y shape:", Y.shape)


numerical_columns = [
    "Age",
    "Study_Hours",
    "Attendance",
    "Previous_Score",
    "Assignment_Score",
    "Final_Score"
]

for col in numerical_columns:
    Q1=df[col].quantile(0.25)
    Q3=df[col].quantile(0.75)

    print(col)
    print("Q1:",Q1)
    print("Q3:",Q3)

for col in numerical_columns:
    Q1=df[col].quantile(0.25)
    Q3=df[col].quantile(0.75)

    IQR = Q3 - Q1

    print(col," IQR:", IQR)

lower=Q1-1.5*IQR
upper=Q3+1.5*IQR
print("lower IQR:",lower)
print("upper IQR:",upper)

plt.figure(figsize=(12,6))
sns.boxplot(data=df[numerical_columns])
plt.title("Boxplot of student perfomence dataset")
plt.xticks(rotation=45)
plt.show()

numerical_columns=df.select_dtypes(include=['number']).columns
for col in numerical_columns:

    Q1=df[col].quantile(0.25)
    Q3=df[col].quantile(0.75)

    IQR = Q3 - Q1

    lower_limit= Q3 - 1.5* IQR
    upper_limit=Q3+1.5*IQR

    outliers=df[
        (df[col]<lower_limit) |
        (df[col]>upper_limit)
    ]

    print(f"\ncolumn:{col}")
    print("outliers before treatment:",len(outliers))

    df[col]=df[col].clip(
        lower=lower_limit,
        upper=upper_limit

    )

    print("\nDataset after outlier treatment:")
    print(df.head())

    df.to_csv("outlier_treated.csv",index=False)

    df_before=df.copy()
    df_after=df.copy()
    print("\nBefore Outlier Treatment:")
    print(df_before.describe())

    print("\nAfter Outlier Treatment:")
    print(df_after.describe()) 

numerical_df=df.select_dtypes(include='number')
correlation_matrix=numerical_df.corr()
print("\ncorreation matrix:")
print(correlation_matrix)

plt.figure(figsize=(12, 8))

sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap='coolwarm',
    fmt='.2f'
)
plt.title("corretation Heatmap")
plt.show()

print("\n positively correlated features:")

positive=correlation_matrix['Final_Score'][
    correlation_matrix['Final_Score'] > 0
]

print(positive.sort_values(ascending=False))

print("\nNegatively correlated features:")

negative=correlation_matrix['Final_Score'][
    correlation_matrix['Final_Score']<0
]

print(negative.sort_values())

strongest=correlation_matrix['Final_Score'].drop('Final_Score').abs().idxmax()

print("\nstrongest correlated feature:")
print(strongest)

print("\ncorrelation value:")
print("correlation_matrix.loc[strongest,'Final_score]")

categorical_columns=df.select_dtypes(include='object').columns
print("categorical columns:")
print(categorical_columns)

df_encoded=pd.get_dummies(
    df,
    columns=[
        'Gender',
        'Internet_Access',
        'Learning_Method',
        'Parental_Education'

    ],
    drop_first=True,
    dtype=int
)

print("\n Encoded Dataset:")
print(df_encoded.head())


print("\nNew Dataset columns:")
print(df_encoded.columns)

print("\n Dataset information:")
print(df_encoded.info())


df_encoded=df_encoded.drop(columns=['Student_ID'])

df_encoded.to_csv("encoded_dataset.csv", index=False)

education_order={
    "school":0,
    "Graduate":1,
    "Postgraduate":2
}

df["Parental_Education"]=df["Parental_Education"].str.strip()
df["Parental_Education"]=df["Parental_Education"].map(education_order)
print("Parental_Education:")
print(df["Parental_Education"].head(10))


df_before_encoding = df.copy()

df=pd.get_dummies(
    df,
    columns=[
        "Gender",
        "Internet_Access",
        "Learning_Method"
    ],
    dtype=int
)

print("\nDataset After One-Hott Encoding:")
print(df.head())


print("\nBefore Encoding:")
print(df_before_encoding.head())

print("\nShape Before Encoding:")
print(df_before_encoding.shape)

# print("\nAfyer Encoding")
# print(df.head())

print("\n Shape After Encoding:")
print(df.shape)


from sklearn.preprocessing import StandardScaler
numerical_features = [
    'Age',
    'Study_Hours',
    'Attendance',
    'Previous_Score',
    'Assignment_Score',
    'Final_Score'
]

standard_scaler = StandardScaler()

standard_scaled_data = standard_scaler.fit_transform(
    df[numerical_features]
)

standard_df = pd.DataFrame(
    standard_scaled_data,
    columns=numerical_features
)

print("\nStandard Scaled Data:")
print(standard_df.head())

from sklearn.preprocessing import MinMaxScaler
minmax_scaler = MinMaxScaler()


minmax_scaled_data = minmax_scaler.fit_transform(
    df[numerical_features]
)

minmax_df = pd.DataFrame(
    minmax_scaled_data,
    columns=numerical_features
)

print("\nMin-Max Scaled Data:")
print(minmax_df.head())

print("\nMinimum values:")
print(minmax_df.min())

print("\nMaximum values:")
print(minmax_df.max())

print("\nOriginal Data:")
print(df[numerical_features].head())

print("\nStandard Scaling:")
print(standard_df.head())

print("\nMin-Max Scaling:")
print(minmax_df.head())

plt.savefig("histogram.png")

df.to_csv("cleaned_preprocessed_dataset.csv", index=False)
standard_df.to_csv("standard_scaled_dataset.csv", index=False)
minmax_df.to_csv("minmax_scaled_dataset.csv", index=False)

print("\nAll datasets saved successfully!")

