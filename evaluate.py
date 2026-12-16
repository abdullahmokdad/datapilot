"""Independent expected values via pandas references. No generated gold labels."""
import argparse,json,math,time
import pandas as pd
from pathlib import Path
from datapilot.data import datasets
from datapilot.engine import Engine
from datapilot.planner import HFPlanner,RulePlanner
def cases():
    ds=datasets();out=[]
    def add(d,q,tool,args,expected):out.append(dict(dataset=d,question=q,tool=tool,args=args,expected=expected))
    for key,cols in {"iris":["sepal_length","sepal_width","petal_length","petal_width"],"wine":["alcohol","malic_acid","ash","magnesium"],"diabetes":["age","bmi","bp","s1"],"sales":["units","revenue","discount"]}.items():
        df=ds[key]
        for c in cols:
            for m,word in [("mean","average"),("median","median"),("sum","total")]:
                add(key,f"What is the {word} of {c}?","aggregate",{"column":c,"metric":m},float(getattr(df[c],m)()))
        for c in cols[:2]:add(key,f"How many missing values in {c}?","missing",{"column":c},int(df[c].isna().sum()))
        add(key,f"Pearson correlation between {cols[0]} and {cols[1]}?","correlation",{"x":cols[0],"y":cols[1]},float(df[cols[0]].corr(df[cols[1]])))
    for key,col,by in [("iris","petal_length","species"),("wine","alcohol","cultivar"),("sales","revenue","region")]:
        for m in ("mean","sum"):
            add(key,f"{m} {col} by {by}","group",{"column":col,"by":by,"metric":m},ds[key].groupby(by)[col].agg(m).to_dict())
    for key,c in [("iris","species"),("wine","cultivar"),("sales","channel")]:
        add(key,f"Frequency distribution of {c}","distribution",{"column":c},ds[key][c].value_counts().to_dict())
    add("sales","Monthly total revenue by date","trend",{"column":"revenue","date":"date","metric":"sum"},ds["sales"].groupby(pd.to_datetime(ds["sales"].date).dt.strftime("%Y-%m")).revenue.sum().to_dict())
    return out,ds
def correct(case,report):
    if not report["complete"] or len(report["evidence"])!=1:return False
    e=report["evidence"][0];r=e["result"];t=case["tool"];expected=case["expected"]
    if e["call"]!={"tool":t,"args":case["args"]}:return False
    if t=="aggregate":actual=r["value"]
    elif t=="missing":actual=r["missing"]
    elif t=="correlation":actual=r["pearson"]
    elif t=="group":actual={x["group"]:x["value"] for x in r["groups"]}
    elif t=="distribution":actual={x["value"]:x["count"] for x in r["counts"]}
    elif t=="trend":actual={x["month"]:x["value"] for x in r["periods"]}
    else:return False
    if isinstance(expected,dict):return set(expected)==set(actual) and all(math.isclose(float(actual[k]),float(v),rel_tol=1e-8,abs_tol=1e-8) for k,v in expected.items())
    return math.isclose(float(actual),float(expected),rel_tol=1e-8,abs_tol=1e-8)
def evaluate(planner,limit=None):
    cs,ds=cases();cs=cs[:limit] if limit else cs;report={"model":planner.name,"n":len(cs),"datasets":{"iris":"sklearn Iris","wine":"sklearn Wine","diabetes":"sklearn Diabetes","sales":"synthetic seed 37"},"modes":{}}
    for mode,budget in [("one_shot_verified",1),("iterative_verified",4)]:
        rows=[]
        for i,c in enumerate(cs):
            r=Engine(ds[c["dataset"]],planner).run(c["question"],max_steps=budget,commit=False)
            rows.append({"id":i,"dataset":c["dataset"],"question":c["question"],"expected":c["expected"],"correct":correct(c,r),"complete":r["complete"],"attempts":r["attempts"],"latency_ms":r["latency_ms"],"errors":r["errors"],"evidence":r["evidence"]})
        report["modes"][mode]={"accuracy":sum(x["correct"] for x in rows)/len(rows),"completion":sum(x["complete"] for x in rows)/len(rows),"attempts_mean":sum(x["attempts"] for x in rows)/len(rows),"latency_mean_ms":sum(x["latency_ms"] for x in rows)/len(rows),"cases":rows}
    return report
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--model");p.add_argument("--limit",type=int);p.add_argument("--out",default="results/rules.json");a=p.parse_args();r=evaluate(HFPlanner(a.model) if a.model else RulePlanner(),a.limit)
    Path(a.out).parent.mkdir(exist_ok=True);Path(a.out).write_text(json.dumps(r,indent=2,allow_nan=False))
    print(json.dumps({k:{a:b for a,b in v.items() if a!="cases"} for k,v in r["modes"].items()},indent=2))
