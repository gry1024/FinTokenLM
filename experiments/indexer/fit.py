"""Train the small dictionary readers on the old symbols, without opening December."""
from method import *


def run():
    assert not set(SOURCE)&set(NEW) and set(BASE)<=set(SOURCE)
    start=time.process_time()
    x,y=panel(SOURCE,True)
    prep=time.process_time()-start
    rows=[]
    for group,assets in (("base",BASE),("source",SOURCE)):
        take=[SOURCE.index(s) for s in assets]
        xx,yy=x[take],y[take]
        models={"book":BOOK,"atoms":NAMES,"training":assets}
        for method in METHODS:
            start=time.process_time()
            models[method]=calibrate(xx,yy,method)
            cost=time.process_time()-start
            print(group,method,round(cost,2),flush=True)
            rows.append(dict(group=group,arm=method,blocks=int(np.prod(xx.shape[:2])),
                             fitting_cpu_s=round(cost,4),prepare_all_source_cpu_s=round(prep,4)))
        save(group+".json",models)
        if group=="base":
            save("readers.json",{k:models[k] for k in ("book","atoms","IPD","W")})
    sheet("fit.csv",rows)
    print("RSS MiB",resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024)


if __name__=="__main__":
    run()
