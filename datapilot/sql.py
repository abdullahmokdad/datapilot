"""Read-only SQL tool over an isolated in-memory copy of a dataset."""
import sqlite3
from .tools import clean
def query(df,sql):
    if len(sql)>2000:raise ValueError("SQL query too long")
    db=sqlite3.connect(":memory:")
    try:
        df.to_sql("data",db,index=False,if_exists="replace")
        db.execute("PRAGMA query_only=ON")
        allowed={sqlite3.SQLITE_SELECT,sqlite3.SQLITE_READ,sqlite3.SQLITE_FUNCTION}
        funcs={"avg","sum","count","min","max","round","abs","coalesce","ifnull","lower","upper","length","substr","total","nullif","typeof"}
        def authorize(op,a,b,c,d):
            if op not in allowed:return sqlite3.SQLITE_DENY
            if op==sqlite3.SQLITE_READ and a!="data":return sqlite3.SQLITE_DENY
            if op==sqlite3.SQLITE_FUNCTION and (b or "").lower() not in funcs:return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK
        db.set_authorizer(authorize);ticks=0
        def progress():
            nonlocal ticks
            ticks+=1
            return int(ticks>2000)
        db.set_progress_handler(progress,1000)
        cursor=db.execute(sql);rows=cursor.fetchmany(101)
        return clean({"columns":[d[0] for d in cursor.description],"rows":[list(r) for r in rows[:100]],"truncated":len(rows)>100})
    finally:db.close()
