import json,subprocess,urllib.parse,time,re,sys
def get(u):
    for i in range(5):
        try:
            o=subprocess.check_output(["curl","-s",u]); 
            if u.startswith("http://export.arxiv"): return o.decode()
            j=json.loads(o)
            if "message" in j and "data" not in j and "results" not in j: time.sleep(5); continue
            return j
        except Exception: time.sleep(4)
    return {}
A=["atomic force microscopy","scanning probe microscopy","scanning tunneling microscopy"]
B=["tip degradation","tip wear","tip contamination","double tip","tip artifact","tip state","tip condition","blunt tip","tip damage","tip change"]
C=["online","real-time","in situ","during scanning","line-by-line","scan line","change point","CUSUM","anomaly detection","early detection","monitoring"]
queries=[]
for b in B:
    for c in C:
        queries.append(f"{b} {c} probe microscopy")
# plus some phrase queries
queries+=["detect tip change during scanning probe microscope imaging","tip apex change detection STM image scan line","sudden tip change detection AFM image","AFM tip wear monitoring during imaging","probe degradation detection atomic force microscopy machine learning","double tip detection scanning probe machine learning","tip artifact classification atomic force microscopy deep learning","quickest change detection microscopy","sequential change detection atomic force microscope","AFM image quality assessment tip"]
log=[];pool={}
for q in queries:
    j=get("https://api.semanticscholar.org/graph/v1/paper/search?query="+urllib.parse.quote(q)+"&fields=title,year,externalIds,abstract&limit=50")
    tot=j.get("total","ERR"); 
    for p in j.get("data",[]) or []:
        k=re.sub(r'\W','',(p.get("title") or "").lower())[:80]
        pool.setdefault(k,{"title":p.get("title"),"year":p.get("year"),"id":(p.get("externalIds") or {}).get("DOI") or (p.get("externalIds") or {}).get("ArXiv"),"abs":p.get("abstract") or "","q":[]})["q"].append("S2:"+q)
    time.sleep(1.2)
    j2=get("https://api.openalex.org/works?search="+urllib.parse.quote(q)+"&per-page=50&select=id,doi,title,publication_year")
    tot2=(j2.get("meta") or {}).get("count","ERR")
    for p in j2.get("results",[]) or []:
        k=re.sub(r'\W','',(p.get("title") or "").lower())[:80]
        pool.setdefault(k,{"title":p.get("title"),"year":p.get("publication_year"),"id":p.get("doi"),"abs":"","q":[]})["q"].append("OA:"+q)
    log.append((q,tot,tot2)); print(q,tot,tot2,file=sys.stderr)
json.dump({"log":log,"pool":pool},open("kw.json","w"))
