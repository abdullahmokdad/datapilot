"""CLI for local or model-powered analysis. No paid APIs."""
import argparse,json
from pathlib import Path
from datapilot.data import datasets,load_csv
from datapilot.engine import Engine,Memory
from datapilot.planner import RulePlanner,HFPlanner
from datapilot.reports import export
p=argparse.ArgumentParser()
p.add_argument("--dataset",choices=["iris","wine","diabetes","sales"],default="iris")
p.add_argument("--csv",help="Optional local CSV overrides the bundled dataset")
p.add_argument("--question",required=True);p.add_argument("--model");p.add_argument("--max-steps",type=int,default=8)
p.add_argument("--memory",default="datapilot.sqlite");p.add_argument("--out",default="analysis_output")
a=p.parse_args()
df=load_csv(a.csv) if a.csv else datasets()[a.dataset]
memory=Memory(a.memory)
try:
    r=Engine(df,HFPlanner(a.model) if a.model else RulePlanner(),memory).run(a.question,max_steps=a.max_steps)
    out=export(r,a.out);df.to_csv(out/"dataset.csv",index=False)
    print(json.dumps({"complete":r["complete"],"model":r["model"],"attempts":r["attempts"],"output":str(out)},indent=2))
finally:memory.close()
