from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.datasets import load_iris,load_diabetes,load_wine
MAX_ROWS=50_000
MAX_COLS=50
def normalize(df):
    if len(df)>MAX_ROWS or len(df.columns)>MAX_COLS: raise ValueError("Dataset limit: 50,000 rows, 50 columns")
    if not len(df): raise ValueError("Dataset is empty")
    df=df.copy();df.columns=[str(c).strip() for c in df.columns]
    if any(not c for c in df.columns) or not df.columns.is_unique:raise ValueError("Columns must have unique nonempty names")
    return df
def load_csv(path):
    return normalize(pd.read_csv(path,nrows=MAX_ROWS+1))
def datasets():
    iris=load_iris(as_frame=True).frame.rename(columns=lambda c:str(c).replace(" (cm)","").replace(" ","_"))
    iris["species"]=iris["target"].map({0:"setosa",1:"versicolor",2:"virginica"});iris=iris.drop(columns="target")
    wine=load_wine(as_frame=True).frame.rename(columns=lambda c:str(c).replace("/","_").replace(" ","_"))
    wine["cultivar"]=wine.pop("target").map({0:"class_0",1:"class_1",2:"class_2"})
    diabetes=load_diabetes(as_frame=True).frame.rename(columns={"target":"progression"})
    rng=np.random.default_rng(37);n=240
    sales=pd.DataFrame({"date":pd.date_range("2025-01-01",periods=n).astype(str),"region":rng.choice(["north","south","west"],n),"channel":rng.choice(["online","store"],n),"units":rng.integers(1,12,n),"revenue":rng.integers(40,900,n).astype(float),"discount":rng.uniform(0,.3,n).round(2)})
    sales.loc[[3,45,101],"revenue"]=np.nan
    return {"iris":iris,"wine":wine,"diabetes":diabetes,"sales":sales}
def schema(df):
    return {"rows":len(df),"columns":[{"name":c,"kind":"numeric" if pd.api.types.is_numeric_dtype(df[c]) else "category","missing":int(df[c].isna().sum()),"unique":int(df[c].nunique())} for c in df.columns]}
