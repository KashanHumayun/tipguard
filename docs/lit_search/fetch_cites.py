import json,urllib.request,urllib.parse,sys,time
seeds={"W2964987940":"Gordon2020","W2925000764":"Gordon2019","W3011762972":"Krull2020","W2963475663":"Rashidi2018","W4390753715":"Barker2024","W4313545458":"Matsunaga2023","W2150297986":"Villarrubia1997","W2775521213":"Gujrati2017","W1965788289":"Liu2010","W2155427403":"Killgore2011"}
out={}
for wid,name in seeds.items():
    cursor="*";items=[]
    while cursor:
        u=f"https://api.openalex.org/works?filter=cites:{wid}&per-page=200&cursor={cursor}&select=id,doi,title,publication_year,abstract_inverted_index"
        import subprocess; j=json.loads(subprocess.check_output(["curl","-s",u]))
        items+=j["results"];cursor=j["meta"].get("next_cursor")
        if not j["results"]:break
    out[name]=items
    print(name,len(items),file=sys.stderr)
json.dump(out,open("oa_cites.json","w"))
