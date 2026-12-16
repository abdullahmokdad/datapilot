import unittest,tempfile
from pathlib import Path
from datapilot.data import datasets
from datapilot.engine import Engine,Memory
from datapilot.sql import query
from datapilot.reports import export
from datapilot.memory_search import search
class Extras(unittest.TestCase):
    def setUp(self):self.df=datasets()["iris"]
    def test_sql(self):
        self.assertEqual(query(self.df,"SELECT COUNT(*) FROM data")["rows"],[[150]])
        for sql in ("DROP TABLE data","SELECT * FROM sqlite_master","ATTACH DATABASE '/tmp/test' AS test","SELECT load_extension('x')"):
            with self.assertRaises(Exception):query(self.df,sql)
    def test_export(self):
        r=Engine(self.df).run("mean petal_length by species")
        with tempfile.TemporaryDirectory() as p:
            export(r,p);self.assertTrue((Path(p)/"report.md").exists());compile((Path(p)/"replay.py").read_text(),"replay","exec")
    def test_memory_search(self):
        m=Memory();Engine(self.df,memory=m).run("mean petal_length");Engine(self.df,memory=m).run("frequency species")
        hits=search(m,"mean petal_length")
        self.assertEqual(hits[0]["question"],"mean petal_length");m.close()
if __name__=="__main__":unittest.main()
