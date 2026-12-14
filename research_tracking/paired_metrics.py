"""Extract a paired metric comparison from one reviewed observation only."""
import math
def paired_counts(row, candidate, control, denominator):
    m=row["metrics"]
    a,b,n=(m[k] for k in (candidate,control,denominator))
    if any(type(x) is not int for x in (a,b,n)) or n<=0 or not 0<=a<=n or not 0<=b<=n:
        raise ValueError("invalid count comparison")
    return {"candidate":a,"control":b,"n":n,"difference_pp":100*(a-b)/n,
            "scope":"descriptive matched-denominator counts; pairing and independence require separate verification"}
