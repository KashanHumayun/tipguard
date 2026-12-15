import json,subprocess,urllib.parse,re,time
B=["tip degradation","tip wear","tip contamination","double tip","tip artifact","tip artefact","tip state","tip condition","blunt tip","tip damage","tip change","tip quality"]
C='("online" OR "on-line" OR "real-time" OR "real time" OR "in situ" OR "during scanning" OR "during imaging" OR "line-by-line" OR "scan line" OR "scanline" OR "change point" OR "CUSUM" OR "anomaly detection" OR "early detection" OR "monitoring")'
A='("atomic force" OR "scanning probe" OR "scanning tunneling" OR "scanning tunnelling" OR AFM OR STM OR SPM)'
log=open("oa_log.tsv","w"); pool={}
for b in B:
    q=f'"{b}" AND {C} AND {A}'
    u="https://api.openalex.org/works?filter=title_and_abstract.search:"+urllib.parse.quote(q)+"&per-page=200&select=id,doi,title,publication_year"
    for t in range(3):
        j=json.loads(subprocess.check_output(["curl","-s",u]) or b"{}")
        if "results" in j: break
        time.sleep(5)
    n=(j.get("meta") or {}).get("count","ERR")
    log.write(f"OpenAlex\t{q}\t{n}\n"); log.flush(); print(b,n)
    for p in j.get("results",[]) or []:
        k=re.sub(r'\W','',(p.get("title") or "").lower())[:80]
        pool.setdefault(k,{"title":p.get("title"),"year":p.get("publication_year"),"doi":p.get("doi"),"q":[]})["q"].append(b)
    time.sleep(1)
json.dump(pool,open("oa_pool.json","w")); print("unique",len(pool))
