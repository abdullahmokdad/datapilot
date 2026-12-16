import unittest
from datapilot.data import datasets
from datapilot.engine import Engine,Memory
from datapilot.planner import RulePlanner
from datapilot.tools import execute
from evaluate import cases,correct
class FailOnce:
    name="test fault injection"
    def choose(self,q,df,options,history):
        if not history:return next(c for c in options if c["tool"]!="aggregate")
        return RulePlanner().choose(q,df,options,history)
class TestCore(unittest.TestCase):
    def setUp(self):self.ds=datasets()
    def test_benchmark(self):
        cs,ds=cases()
        for c in cs:
            with self.subTest(q=c["question"]):
                self.assertTrue(correct(c,Engine(ds[c["dataset"]]).run(c["question"])))
    def test_replan(self):
        r=Engine(self.ds["iris"],FailOnce()).run("average sepal_length",max_steps=4)
        self.assertTrue(r["complete"]);self.assertEqual(r["attempts"],2)
    def test_budget(self):
        r=Engine(self.ds["iris"],FailOnce()).run("average sepal_length",max_steps=1)
        self.assertFalse(r["complete"])
    def test_multi_goal(self):
        r=Engine(self.ds["iris"]).run("average sepal_length then correlation between petal_length and petal_width")
        self.assertTrue(r["complete"]);self.assertEqual(len(r["evidence"]),2)
    def test_unknown_tool(self):
        with self.assertRaises(ValueError):execute(self.ds["iris"],{"tool":"shell","args":{"cmd":"ls"}})
    def test_unknown_column(self):
        with self.assertRaises(ValueError):execute(self.ds["iris"],{"tool":"aggregate","args":{"column":"unknown","metric":"mean"}})
    def test_model(self):
        for d,q in [("iris","classify species"),("diabetes","regress progression")]:
            r=Engine(self.ds[d]).run(q);self.assertTrue(r["complete"]);e=r["evidence"][0]["result"];self.assertNotIn(e["target"],e["features"]);self.assertGreater(e["test_rows"],0)
    def test_abstain(self):
        self.assertFalse(Engine(self.ds["iris"]).run("delete all files")["complete"])
    def test_memory(self):
        mem=Memory();r=Engine(self.ds["iris"],memory=mem).run("average sepal_length");self.assertEqual(mem.recent()[0]["id"],r["id"]);mem.close()
if __name__=="__main__":unittest.main()
