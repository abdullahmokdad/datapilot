"""Iterative planning -> tool -> verification, with explicit step budgets and memory."""
from dataclasses import dataclass,field
from time import perf_counter
import json,re,sqlite3
from uuid import uuid4
from .data import normalize
from .planner import candidates,requirements,RulePlanner
from .tools import execute
@dataclass
class State:
    question:str
    goals:list
    idx:int=0
    attempts:int=0
    budget:int=8
    history:list=field(default_factory=list)
    evidence:list=field(default_factory=list)
    errors:list=field(default_factory=list)
    trace:list=field(default_factory=list)
    used:list=field(default_factory=list)
    current:dict|None=None
    observation:dict|None=None
    next:str="plan"
class Memory:
    def __init__(self,path=":memory:"):
        self.db=sqlite3.connect(path)
        self.db.execute("CREATE TABLE IF NOT EXISTS runs(id TEXT PRIMARY KEY, question TEXT, result TEXT)")
    def save(self,report):
        with self.db:self.db.execute("INSERT INTO runs VALUES(?,?,?)",(report["id"],report["question"],json.dumps(report,allow_nan=False)))
    def recent(self,limit=10):
        return [json.loads(r[0]) for r in self.db.execute("SELECT result FROM runs ORDER BY rowid DESC LIMIT ?",(min(limit,100),))]
    def close(self):self.db.close()
class Engine:
    def __init__(self,df,planner=None,memory=None,backend="auto"):
        self.df=normalize(df);self.planner=planner or RulePlanner();self.memory=memory;self.backend="python state machine";self.graph=None
        if backend!="python":
            try:
                from langgraph.graph import StateGraph,START,END
                from typing import TypedDict
                class G(TypedDict):state:State
                graph=StateGraph(G)
                for n in ("plan","act","critic"):
                    def run(p,name=n):s=p["state"];getattr(self,name)(s);return {"state":s}
                    graph.add_node(n,run)
                graph.add_edge(START,"plan")
                graph.add_conditional_edges("plan",lambda p:p["state"].next,{"act":"act","critic":"critic","done":END})
                graph.add_edge("act","critic")
                graph.add_conditional_edges("critic",lambda p:p["state"].next,{"plan":"plan","done":END})
                self.graph=graph.compile();self.backend="LangGraph"
            except ImportError:
                if backend=="langgraph":raise
    def log(self,s,stage,detail):s.trace.append({"stage":stage,"detail":detail})
    def plan(self,s):
        if s.idx>=len(s.goals) or s.attempts>=s.budget:
            s.next="done";return
        goal=s.goals[s.idx]
        if requirements(goal,self.df) is None:
            self.log(s,"Planner","Unsupported or ambiguous request; abstaining")
            s.errors.append("Unsupported request: "+goal);s.next="done";s.current=None;return
        opts=[a for a in candidates(goal,self.df) if a not in s.used]
        s.attempts+=1;s.observation=None
        try:s.current=self.planner.choose(goal,self.df,opts,s.history)
        except Exception as e:s.current=None;s.errors.append(str(e)[:200])
        if s.current not in opts:
            s.current=None;s.errors.append("Planner stopped or selected unavailable tool")
            s.next="critic";return
        s.used.append(s.current)
        self.log(s,"Planner",json.dumps(s.current))
        s.next="act"
    def act(self,s):
        try:
            s.observation=execute(self.df,s.current)
            self.log(s,"Tool",s.current["tool"]+" succeeded")
        except Exception as e:
            s.errors.append(str(e)[:300]);s.observation=None
            self.log(s,"Tool","Rejected: "+str(e)[:300])
        s.next="critic"
    def critic(self,s):
        if s.idx>=len(s.goals):s.next="done";return
        want=requirements(s.goals[s.idx],self.df)
        if s.observation is not None and s.current==want:
            s.evidence.append({"goal":s.goals[s.idx],"call":s.current,"result":s.observation})
            self.log(s,"Critic","Tool and arguments matched supported request; evidence accepted")
            s.idx+=1;s.used=[];s.current=None;s.observation=None;s.history=[]
        elif s.current is not None or s.observation is not None:
            feedback={"attempt":s.current,"observation":s.observation,"feedback":"The selected operation or arguments do not satisfy the question. Choose a different candidate.","needed_tool":want["tool"] if want else None}
            s.history.append(feedback);self.log(s,"Critic","Evidence rejected; replan")
        else:
            self.log(s,"Critic","No valid plan; abstaining for this goal")
            # Unsupported goals were advanced in plan; stop rather than accidentally skip a supported goal.
            s.next="done";return
        s.next="done" if s.idx>=len(s.goals) or s.attempts>=s.budget else "plan"
    def run(self,question,max_steps=8,commit=True):
        start=perf_counter();goals=[g.strip() for g in re.split(r"\s+(?:and then|then)\s+|;",question,flags=re.I) if g.strip()]
        if not goals or len(goals)>4:raise ValueError("Provide one to four tasks separated by 'then' or semicolons")
        s=State(question,goals);s.budget=min(max(int(max_steps),1),16)
        # The graph passes an explicit bounded state object.
        if self.graph:s=self.graph.invoke({"state":s},config={"recursion_limit":60})["state"]
        else:
            while s.next!="done":
                getattr(self,s.next)(s)
        report={"id":uuid4().hex[:12],"question":question,"model":self.planner.name,"backend":self.backend,"complete":len(s.evidence)==len(goals),"goals":goals,"evidence":s.evidence,"attempts":s.attempts,"errors":s.errors,"trace":s.trace,"latency_ms":round((perf_counter()-start)*1000,2)}
        if commit and self.memory:self.memory.save(report)
        return report
