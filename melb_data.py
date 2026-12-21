import numpy as np
import pandas as pd 
import matplotlib.pyplot as plt
df=pd.read_csv("melb_data.csv")
print(df.info())
print(df.columns)

# car-----float64
# building area-----float64
# yearbuilt-----float64
# council area-----str

df["Car"]=df["Car"].fillna(df["Car"].mean())
df["BuildingArea"]=df["BuildingArea"].fillna(df["BuildingArea"].mean())
df["YearBuilt"]=df["YearBuilt"].fillna(df["YearBuilt"].mean())
councilarea=df["CouncilArea"].mode()[0]
df["CouncilArea"]=df["CouncilArea"].fillna(councilarea)

print(df.isnull().sum())

# converting strings into numeric for cleaning data
# df["Suburb"]=pd.to_numeric(df["Suburb"], errors="coerce")

df.to_csv("melb_data_clean.csv")
