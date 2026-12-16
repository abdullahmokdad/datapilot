"""Local MCP stdio server: no external network or arbitrary code execution."""
from mcp.server.fastmcp import FastMCP
from datapilot.data import datasets,schema
from datapilot.tools import execute
from datapilot.sql import query
mcp=FastMCP("DataPilot")
DATA=datasets()
@mcp.tool()
def list_datasets()->list[str]:
    """List bundled demonstration datasets."""
    return list(DATA)
@mcp.tool()
def describe_dataset(dataset:str)->dict:
    """Return schema and missingness, with no raw private data."""
    return schema(DATA[dataset])
@mcp.tool()
def run_analysis(dataset:str,tool:str,args:dict)->dict:
    """Execute one typed analysis operation from the safe registry."""
    return execute(DATA[dataset],{"tool":tool,"args":args})
@mcp.tool()
def read_only_sql(dataset:str,sql:str)->dict:
    """Run a bounded SELECT against the in-memory table data."""
    return query(DATA[dataset],sql)
if __name__=="__main__":mcp.run(transport="stdio")
