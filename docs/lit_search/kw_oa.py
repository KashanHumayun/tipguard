import json,subprocess,urllib.parse,re,sys
B=["tip degradation","tip wear","tip contamination","double tip","tip artifact","tip state","tip condition","blunt tip","tip damage","tip change"]
C=["online","real-time","in situ","during scanning","line-by-line","scan line","change point","CUSUM","anomaly detection","early detection","monitoring"]
A='("atomic force" OR "scanning probe" OR "scanning tunneling" OR AFM OR STM OR SPM)'
log=open("oa_log.tsv","w"); pool={}
for b in B:
  for c in C:
    q=f'"{b}" AND "{c}" AND {A}'
    u="https://api.openalex.org/works?filter=title_and_abstract.search:"+urllib.parse.quote(q)+"&per-page=100&select=id,doi,title,publication_year"
    j=json.loads(subprocess.check_output(["curl","-s",u]) or b"{}")
    n=(j.get("meta") or {}).get("count","ERR")
    log.write(f"{q}\t{n}\n"); log.flush()
    for p in j.get("results",[]) or []:
      k=re.sub(r'\W','',(p.get("title") or "").lower())[:80]
      pool.setdefault(k,{"title":p.get("title"),"year":p.get("publication_year"),"doi":p.get("doi"),"q":[]})["q"].append(f"{b}|{c}")
json.dump(pool,open("oa_pool.json","w"))
print("unique",len(pool))
