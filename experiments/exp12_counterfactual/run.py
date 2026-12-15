import sys, time, json
from plan import *  # noqa
if __name__ == "__main__":
    A, B, C = plan_all()
    t = time.time()
    for name, jobs in (("A", A), ("B", B), ("C", C)):
        if name in sys.argv[1:]:
            run_jobs(jobs, 3)
            print(name, "done", time.time() - t, flush=True)
