"""Post-result stress scenarios. They never enter the frozen primary comparison."""
from execute import *
CASES={
    "hold5":dict(minimum=5.),
    "carry1k":dict(initial_cash=1000.,cap=.01,carry=True),
    "carry10k":dict(initial_cash=10000.,cap=.01,carry=True),
    "carry100k":dict(initial_cash=100000.,cap=.01,carry=True),
}
if __name__=="__main__":
    rows=[]
    for part in SPLITS:
        d=output(part)
        p=plans(d)
        # The main continuous decision and the original fixed position baselines.
        labels=[(f,n) for f,n in p if f in ("mixed","passive")]
        cube=np.stack([p[k] for k in labels],axis=1)
        del p
        for name,opt in CASES.items():
            rows.extend(book(part,d,cube,labels,name,**opt))
            note(part,name)
        del cube,d
    write_rows("participation",rows)
