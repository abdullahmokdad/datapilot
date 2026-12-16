"""No arbitrary code or SQL, only typed data operations on the in-memory frame."""
import math,json
import numpy as np,pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.dummy import DummyClassifier,DummyRegressor
from sklearn.metrics import mean_absolute_error,r2_score,balanced_accuracy_score
from .data import schema
def clean(value):
    if isinstance(value,np.generic):return clean(value.item())
    if isinstance(value,float) and not math.isfinite(value):return None
    if isinstance(value,dict):return {str(k):clean(v) for k,v in value.items()}
    if isinstance(value,(list,tuple)):return [clean(x) for x in value]
    return value
def check_col(df,c,numeric=False):
    if c not in df.columns:raise ValueError("Unknown column: "+str(c))
    if numeric and not pd.api.types.is_numeric_dtype(df[c]):raise ValueError("Not a numeric column: "+c)
def profile(df,**kw):return schema(df)
def missing(df,column):
    check_col(df,column);return {"column":column,"missing":int(df[column].isna().sum()),"rows":len(df)}
def aggregate(df,column,metric):
    check_col(df,column,True)
    if metric not in {"mean","sum","median","min","max","std"}:raise ValueError("Unsupported metric")
    x=df[column].dropna()
    if len(x)==0:raise ValueError("No numeric observations")
    return {"column":column,"metric":metric,"value":float(getattr(x,metric)()),"n":len(x)}
def group(df,column,by,metric):
    check_col(df,column,True);check_col(df,by)
    if by==column:raise ValueError("Group column must differ from value")
    if metric not in {"mean","sum","median","min","max"}:raise ValueError("Unsupported group metric")
    if df[by].nunique()>100:raise ValueError("Too many groups; use a lower-cardinality column")
    g=df.groupby(by,dropna=True)[column].agg([metric,"count"]).reset_index()
    g.columns=["group","value","n"]
    return {"column":column,"by":by,"metric":metric,"groups":g.to_dict("records")}
def correlation(df,x,y):
    check_col(df,x,True);check_col(df,y,True)
    if x==y:raise ValueError("Correlation requires two different columns")
    p=df[[x,y]].dropna()
    if len(p)<3 or p[x].nunique()<2 or p[y].nunique()<2:raise ValueError("Insufficient paired nonconstant values")
    return {"x":x,"y":y,"pearson":float(p[x].corr(p[y])),"n":len(p)}
def distribution(df,column):
    check_col(df,column)
    if df[column].nunique()>100:raise ValueError("Too many unique values for frequency table")
    v=df[column].value_counts(dropna=True)
    return {"column":column,"counts":[{"value":str(k),"count":int(n)} for k,n in v.items()],"missing":int(df[column].isna().sum())}
def trend(df,column,date,metric):
    check_col(df,column,True);check_col(df,date)
    if metric not in {"mean","sum"}:raise ValueError("Unsupported trend metric")
    t=pd.to_datetime(df[date],errors="coerce")
    if not t.notna().any():raise ValueError("No valid dates")
    s=df.assign(_period=t.dt.to_period("M").astype(str)).loc[t.notna()].groupby("_period")[column].agg(metric)
    return {"column":column,"date":date,"metric":metric,"periods":[{"month":str(k),"value":float(v)} for k,v in s.items()],"invalid_dates":int(t.isna().sum())}
def model(df,target,kind):
    check_col(df,target)
    if kind not in {"regression","classification"}:raise ValueError("Unknown model task")
    d=df.dropna(subset=[target]);y=d[target];X=d.drop(columns=[target])
    # Reject exact target copies and obvious identifier/date columns; not a complete leakage detector.
    excluded=[c for c in X if c.lower().endswith("_id") or c.lower() in {"id","date"} or X[c].astype(str).equals(y.astype(str))]
    X=X.drop(columns=excluded)
    if not len(X.columns) or len(d)<40:raise ValueError("Insufficient features or rows")
    if kind=="regression" and not pd.api.types.is_numeric_dtype(y):raise ValueError("Regression target must be numeric")
    if kind=="classification" and (y.nunique()<2 or y.nunique()>20 or y.value_counts().min()<3):raise ValueError("Classification target must have 2-20 populated classes")
    # Target and duplicates removed BEFORE splitting; preprocessing fitted on train only.
    joined=pd.concat([X,y.rename("__target__")],axis=1).drop_duplicates()
    X=joined.drop(columns="__target__");y=joined["__target__"]
    strat=y if kind=="classification" else None
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=.25,random_state=42,stratify=strat)
    nums=X.select_dtypes(include="number").columns.tolist();cats=[c for c in X if c not in nums]
    prep=ColumnTransformer([("numeric",Pipeline([("impute",SimpleImputer(strategy="median")),("scale",StandardScaler())]),nums),("categorical",Pipeline([("impute",SimpleImputer(strategy="most_frequent")),("encode",OneHotEncoder(handle_unknown="ignore"))]),cats)])
    est=Ridge(alpha=1) if kind=="regression" else LogisticRegression(max_iter=1000)
    pipe=Pipeline([("preprocess",prep),("model",est)]);pipe.fit(Xtr,ytr);pred=pipe.predict(Xte)
    base=DummyRegressor(strategy="mean") if kind=="regression" else DummyClassifier(strategy="most_frequent");base.fit(Xtr,ytr);bp=base.predict(Xte)
    scores={"mae":mean_absolute_error(yte,pred),"baseline_mae":mean_absolute_error(yte,bp),"r2":r2_score(yte,pred)} if kind=="regression" else {"balanced_accuracy":balanced_accuracy_score(yte,pred),"baseline_balanced_accuracy":balanced_accuracy_score(yte,bp)}
    return {"target":target,"kind":kind,"train_rows":len(Xtr),"test_rows":len(Xte),"features":X.columns.tolist(),"excluded":excluded,"scores":scores,"split":"random holdout, seed 42; not appropriate for temporal forecasting"}
REGISTRY={"profile":profile,"missing":missing,"aggregate":aggregate,"group":group,"correlation":correlation,"distribution":distribution,"trend":trend,"model":model}
def execute(df,call):
    if call["tool"] not in REGISTRY:raise ValueError("Tool not allowed")
    return clean(REGISTRY[call["tool"]](df,**call.get("args",{})))
