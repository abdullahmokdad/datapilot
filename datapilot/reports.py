"""Export grounded evidence and replayable tool calls, not generated claims."""
from pathlib import Path
import json
def export(report,folder):
    p=Path(folder);p.mkdir(parents=True,exist_ok=True)
    (p/"analysis.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    lines=["# DataPilot analysis",f"Question: {report['question']}",f"Planner: {report['model']}",f"Complete: {report['complete']}",f"Attempts: {report['attempts']}","## Verified evidence"]
    for e in report["evidence"]:
        lines.extend(["### "+e["goal"],"Tool: `"+json.dumps(e["call"])+"`","\x60\x60\x60json",json.dumps(e["result"],indent=2,ensure_ascii=False),"\x60\x60\x60"])
    lines.extend(["## Trace"]+[f"- {x['stage']}: {x['detail']}" for x in report["trace"]])
    if not report["complete"]:lines.append("\nIncomplete analysis: no unsupported answer was generated.")
    (p/"report.md").write_text("\n\n".join(lines),encoding="utf-8")
    calls=[e["call"] for e in report["evidence"]]
    (p/"replay.py").write_text("import json,sys\nfrom pathlib import Path\nsys.path.insert(0,str(Path.cwd()))\nfrom datapilot.data import load_csv\nfrom datapilot.tools import execute\ndf=load_csv(sys.argv[1])\ncalls=json.loads("+repr(json.dumps(calls))+")\nfor call in calls:\n    print(json.dumps(execute(df,call),indent=2))\n",encoding="utf-8")
    return p
