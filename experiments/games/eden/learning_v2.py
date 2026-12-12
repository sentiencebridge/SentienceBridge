"""Versioned bounded Q-table checkpoint; local trusted host files only."""
import json,math,os,tempfile
from pathlib import Path
from world_v1 import ACTIONS
MAX_STATES=4096
def validate_key(k):
    return (type(k) is tuple and len(k)==5 and type(k[0]) is int and k[0] in (0,1)
            and type(k[1]) is tuple and len(k[1])==4 and all(type(v) is int and v in (0,1) for v in k[1])
            and type(k[2]) is tuple and len(k[2])==2 and (k[2]==(2,2) or all(type(v) is int and v in (-1,0,1) for v in k[2]))
            and k[3] in ("floor","source","depot") and type(k[4]) is int and k[4] in (0,1))
def validate_values(v):return type(v) is list and len(v)==len(ACTIONS) and all(type(x) in (int,float) and math.isfinite(x) and abs(x)<=1000 for x in v)
def save(path,table,episodes):
    if type(episodes) is not int or not 0<=episodes<=10000 or len(table)>MAX_STATES or any(not validate_key(k) or not validate_values(v) for k,v in table.items()):raise ValueError("invalid checkpoint")
    path=Path(path);payload={"version":2,"episodes":episodes,"actions":list(ACTIONS),"rows":[[list(k),v] for k,v in sorted(table.items())]}
    fd,tmp=tempfile.mkstemp(dir=path.parent,prefix=".eden-")
    try:
        with os.fdopen(fd,"w") as f:json.dump(payload,f,allow_nan=False,separators=(",",":"));f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)
def load(path):
    with open(path,"rb") as f:raw=f.read(1000001)
    if len(raw)>1000000:raise ValueError("oversized checkpoint")
    p=json.loads(raw)
    if type(p) is not dict or set(p)!={"version","episodes","actions","rows"} or p["version"]!=2 or p["actions"]!=list(ACTIONS) or type(p["episodes"]) is not int or not 0<=p["episodes"]<=10000 or type(p["rows"]) is not list or len(p["rows"])>MAX_STATES:raise ValueError("invalid checkpoint")
    result={}
    for row in p["rows"]:
        if type(row) is not list or len(row)!=2 or type(row[0]) is not list or len(row[0])!=5:raise ValueError("invalid row")
        k,v=row;k=(k[0],tuple(k[1]),tuple(k[2]),k[3],k[4])
        if not validate_key(k) or not validate_values(v) or k in result:raise ValueError("invalid row")
        result[k]=v
    return result,p["episodes"]
