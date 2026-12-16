"""Optional local vector search over prior questions; results never authorize analysis."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
def search(memory,question,k=5):
    reports=memory.recent(100)
    if not reports:return []
    try:matrix=TfidfVectorizer().fit_transform([r["question"] for r in reports]+[question]).toarray().astype("float32")
    except ValueError:return []
    train=matrix[:-1];q=matrix[-1:]
    try:
        import faiss
        idx=faiss.IndexFlatIP(train.shape[1]);idx.add(train)
        vals,ids=idx.search(q,min(k,len(train)));pairs=zip(vals[0],ids[0])
    except ImportError:
        scores=train@q[0];ids=np.argsort(-scores)[:k];pairs=((scores[i],i) for i in ids)
    return [{"id":reports[int(i)]["id"],"question":reports[int(i)]["question"],"similarity":float(v),"complete":reports[int(i)]["complete"]} for v,i in pairs if v>0]
