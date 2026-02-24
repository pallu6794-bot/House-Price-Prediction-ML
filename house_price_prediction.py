import pandas as pd
import numpy as np

#load dataset
data=pd.read_csv("train.csv")

#show first 5 rows
print(data.head())

print("\nDataset Shape:")
print(data.shape)

print("\nColumn Names:")
print(data.columns)

print("\nMissing Values:")
print(data.isnull().sum())

print("\nDataset Info:")
print(data.info())

print("\nStatistical Summary:")
print(data.describe())

#fill numeric missing values with mean
numeric_cols=data.select_dtypes(include=['int64','float64']).columns
data[numeric_cols]=data[numeric_cols].fillna(data[numeric_cols].mean())
print("\nTotal Missing Values After Filling:")
print(data.isnull().sum().sum())

#convert categorical columns to numeric using one-hot encoding

print("Shape after encoding:",data.shape)

#seperate features and target
y=data["SalePrice"]
X=data.drop("SalePrice",axis=1)

#now encode only X
X=pd.get_dummies(X,drop_first=True)

print("X shape:",X.shape)
print("y shape:",y.shape)

from sklearn.model_selection import train_test_split

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

print("Training shape:",X_train.shape)
print("Testing shape:",X_test.shape)