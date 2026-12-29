import duckdb,json,urllib.request,sys,os
G=dict(north='p236 p244 p227 p278 p277 p269 p282 p286 p287 p267 p270 p230',
 south='p225 p228 p229 p231 p240 p257 p268 p258 p232 p226 p254 p243 p250 p274 p276',
 ny='p297 p306 p360 p361', us='p294 p299 p300 p305 p318 p333 p334 p339 p341 p311 p329 p330 p308 p301 p310 p345 p362')
json.dump(G,open('groups.json','w'))
who=' '.join(G.values()).split()
u=json.load(urllib.request.urlopen("https://huggingface.co/api/datasets/sanchit-gandhi/vctk/parquet"))["default"]["train"]
c=duckdb.connect(); c.execute("install httpfs; load httpfs; set threads=4; set memory_limit='3GB'; set preserve_insertion_order=false")
meta={}
for i,x in enumerate(u):
    n=0
    r=c.execute("select speaker_id,text_id,text,file,accent,region,gender,audio.bytes from read_parquet(?) where text_id<='024' and speaker_id in (select unnest(?)) and file like '%mic1%'",[x,who])
    while (row:=r.fetchone()):
        s,t,text,f,a,g,ge,b=row; open(f'clips/{s}_{t}.flac','wb').write(b); meta[f'{s}_{t}']=(text,a,g,ge); n+=1
    json.dump(meta,open('meta.json','w'))
    print(i,len(u),n,flush=True)
