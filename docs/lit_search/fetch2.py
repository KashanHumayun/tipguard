import json,subprocess,sys,time
def get(u):
    for i in range(4):
        try:
            return json.loads(subprocess.check_output(["curl","-s",u]))
        except Exception as e: time.sleep(3)
    return {}
seeds={"W2964987940":("Gordon2020","10.1088/2632-2153/ab42ec"),"W2925000764":("Gordon2019","10.1063/1.5099590"),"W3011762972":("Krull2020","10.1038/s42005-020-0317-3"),"W2963475663":("Rashidi2018","10.1021/acsnano.8b02208"),"W4390753715":("Barker2024","10.1021/acsnano.3c10597"),"W4313545458":("Matsunaga2023","10.1038/s41598-022-27057-2"),"W2150297986":("Villarrubia1997","10.6028/jres.102.030"),"W2775521213":("Gujrati2017","10.1109/NANO.2017.8117292"),"W1965788289":("Liu2010","10.1021/nn100246g"),"W2155427403":("Killgore2011","10.1002/smll.201002116")}
oa={};s2={}
for wid,(name,doi) in seeds.items():
    items=[];p=1
    while True:
        j=get(f"https://api.openalex.org/works?filter=cites:{wid}&per-page=200&page={p}&select=id,doi,title,publication_year")
        r=j.get("results",[]);items+=r
        if len(r)<200:break
        p+=1
    oa[name]=items
    items2=[];off=0
    while True:
        j=get(f"https://api.semanticscholar.org/graph/v1/paper/DOI:{doi}/citations?fields=title,year,externalIds,abstract&limit=1000&offset={off}")
        d=j.get("data",[]);items2+=d
        if "next" not in j or not d:break
        off=j["next"];time.sleep(1.5)
    s2[name]=items2
    print(name,"OA",len(items),"S2",len(items2),j.get("message",""),file=sys.stderr)
    time.sleep(1.5)
json.dump({"oa":oa,"s2":s2},open("cites.json","w"))
