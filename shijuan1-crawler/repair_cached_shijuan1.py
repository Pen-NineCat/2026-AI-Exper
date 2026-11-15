#!/usr/bin/env python3
"""仅使用现有 DOC 缓存重建数据，不访问网络。"""
import json,re,subprocess,hashlib,uuid,collections
from pathlib import Path
from shijuan1_scraper import parse_doc

OUT=Path('data_shijuan1_repaired');OUT.mkdir(exist_ok=True)
items=json.load(open('shijuan_items.json',encoding='utf-8'))
records=collections.defaultdict(list);seen=collections.defaultdict(set);docs_count=0
for item in items:
    stem=re.search(r'(\d+)\.html',item['url'])[1]
    folder=Path('shijuan1_work')/stem
    if not folder.exists():continue
    for doc in folder.rglob('*.doc'):
        cp=subprocess.run(['antiword',str(doc)],capture_output=True,timeout=30)
        if cp.returncode:continue
        docs_count+=1
        text=cp.stdout.decode('utf-8',errors='replace')
        for r in parse_doc(text,item['title']):
            kind=r['type'];fp=hashlib.sha256(re.sub(r'\s','',r['text']).encode()).hexdigest()
            if fp not in seen[kind]:seen[kind].add(fp);records[kind].append(r)

names={'reading':'reading.json','seven choose five':'seven_choose_five.json','cloze':'cloze.json','grammar_fill':'grammar_fill.json'}
summary={};combined=[]
for kind,filename in names.items():
    valid=[];rejected=[]
    for r in records[kind]:
        try:
            uuid.UUID(r['id'],version=1);assert len(r['text'])>=80
            if kind in {'reading','cloze'}:
                assert len(r['question'])>=3
                for q in r['question']:
                    assert q['answer'] in 'ABCD';assert all(q['option_'+c] for c in 'abcd')
                    if kind=='reading':assert q['question_content']
                if kind=='cloze':assert len(r['question']) in {15,20}
            elif kind=='seven choose five':
                assert len(r['answer'])==5 and all(a in 'ABCDEFG' for a in r['answer'])
                assert all(r['option_'+c] for c in 'abcdefg')
            else:
                assert len(r['answer'])==10
                assert all(a and '_' not in a and len(a)<120 for a in r['answer'])
            valid.append(r)
        except (AssertionError,KeyError,ValueError) as e:rejected.append({'source':r['source'],'reason':str(e)})
    (OUT/filename).write_text(json.dumps(valid,ensure_ascii=False,indent=2),encoding='utf-8')
    (OUT/(kind.replace(' ','_')+'_rejected.json')).write_text(json.dumps(rejected,ensure_ascii=False,indent=2),encoding='utf-8')
    summary[kind]={'valid':len(valid),'rejected':len(rejected)};combined.extend(valid)
(OUT/'dataset.json').write_text(json.dumps(combined,ensure_ascii=False,indent=2),encoding='utf-8')
(OUT/'repair_summary.json').write_text(json.dumps({'docs_processed':docs_count,'types':summary},ensure_ascii=False,indent=2))
print(json.dumps({'docs_processed':docs_count,'types':summary},ensure_ascii=False,indent=2))
