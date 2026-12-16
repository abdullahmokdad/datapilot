from pathlib import Path
from io import BytesIO
from threading import Lock
import os,json
import pandas as pd
from fastapi import FastAPI,HTTPException,Request as HTTPRequest
from fastapi.responses import FileResponse
from pydantic import BaseModel,Field
from datapilot.data import datasets,normalize,schema,MAX_ROWS
from datapilot.engine import Engine
from datapilot.planner import RulePlanner,HFPlanner
from datapilot.sql import query
app=FastAPI(title="DataPilot",description="Bounded analytical agent with typed tools. Local demo.")
root=Path(__file__).parent
data=datasets();planner=HFPlanner(os.environ["DATAPILOT_MODEL"]) if os.getenv("DATAPILOT_MODEL") else RulePlanner()
lock=Lock()
class Case(BaseModel):
    dataset:str
    question:str=Field(min_length=1,max_length=1000)
    max_steps:int=Field(default=8,ge=1,le=16)
class SQLCase(BaseModel):
    dataset:str
    sql:str=Field(min_length=1,max_length=2000)
@app.get("/")
def index():return FileResponse(root/"web/index.html")
@app.get("/api/datasets")
def list_data():return {"datasets":list(data),"planner":planner.name}
@app.get("/api/schema/{dataset}")
def get_schema(dataset:str):
    if dataset not in data:raise HTTPException(404)
    return schema(data[dataset])
@app.post("/api/upload")
async def upload(request:HTTPRequest):
    chunks=[];n=0
    async for c in request.stream():
        n+=len(c)
        if n>5_000_000:raise HTTPException(413,"CSV exceeds 5 MB")
        chunks.append(c)
    try:df=normalize(pd.read_csv(BytesIO(b"".join(chunks)),nrows=MAX_ROWS+1))
    except Exception as e:raise HTTPException(400,str(e)[:200])
    with lock:data["uploaded"]=df
    return schema(df)
@app.post("/api/analyze")
def analyze(req:Case):
    if req.dataset not in data:raise HTTPException(404)
    try:
        with lock:return Engine(data[req.dataset],planner).run(req.question,max_steps=req.max_steps,commit=False)
    except Exception as e:raise HTTPException(400,str(e)[:200])
@app.post("/api/sql")
def sql(req:SQLCase):
    if req.dataset not in data:raise HTTPException(404)
    try:return query(data[req.dataset],req.sql)
    except Exception as e:raise HTTPException(400,str(e)[:200])
@app.get("/api/benchmark")
def benchmark():return FileResponse(root/"results/rules.json")
