"""Amendment 23: the development run, scored question by question, from the result files (python amend23_dev.py)."""
import json,sys,glob
sys.path.insert(0,'.')
from score_lists import close
q={x['id']:x['question'] for x in json.load(open('questions_n3.json'))};g=json.load(open('gold_n3.json'))
print("# Amendment 23, development run (16 questions, one run)")
for a,f in (('s0','S0'),('s1e','S1'),('qg','S2')):
  rs=[json.loads(l) for l in open(f'results/qwen38-27b-ilaas-a23-{a}/dev/{f}.jsonl')]
  ok=[close(r['answer'],g[r['id']]['gold']) for r in rs]
  print(a,len(rs),'records, right',sum(ok),'; no answer',sum(r['answer'] is None for r in rs),'; retries',sum(len(r['usage'].get('retries',[])) for r in rs),'; mean s',round(sum(r['seconds'] for r in rs)/len(rs)))
  for r,o in zip(rs,ok):
    print('  ',r['id'],int(o),r['answer'],round(g[r['id']]['gold'],5),r['steps'],r['error'][:150])
    if not o and a!='s0' and '-v' in sys.argv: print(q[r['id']],'\n',r['final_query'],'\n')
