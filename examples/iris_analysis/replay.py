import json,sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
from datapilot.data import load_csv
from datapilot.tools import execute
df=load_csv(sys.argv[1])
calls=json.loads('[{"tool": "group", "args": {"column": "petal_length", "by": "species", "metric": "mean"}}, {"tool": "correlation", "args": {"x": "petal_length", "y": "petal_width"}}]')
for call in calls:
    print(json.dumps(execute(df,call),indent=2))
