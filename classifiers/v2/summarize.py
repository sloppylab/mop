import json
f=json.load(open('work/ft_results.json'));e=json.load(open('work/emb_results.json'))
print(f['sizes']);print(f['cfg']);print(f['size_mb'])
for k in ['edu6','edu3','llm','boil']:
    print(k,'FT',{a:round(b,3) for a,b in f['heldout'][k].items() if isinstance(b,float)}, '\n  FTZ',{a:round(b,3) for a,b in f['heldout_ftz'][k].items() if isinstance(b,float)},'\n  EMB',{a:round(b,3) for a,b in e['heldout'][k].items() if isinstance(b,float)})
    print('  lc ft',[(v['n_train'],round(v['mean'],3),round(v['std'],3)) for v in f['lc'][k].values()],'emb',[round(v['mean'],3) for v in e['lc'][k].values()])
for k in ['edu6','edu3']: print(k,'edu3 sub FT',f['heldout'][k].get('edu3'),'EMB',e['heldout'][k].get('edu3'))
print(json.dumps(f['v1_heldout'])[:1800])
