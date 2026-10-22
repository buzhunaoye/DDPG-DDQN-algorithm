import argparse,csv,json,statistics,time
from pathlib import Path
from runtime import METHODS,SEARCH,canonical,config,load_agent,rollout
def aggregate(rows):
 metrics=['dvr','on_time_rate','completion_rate','completed_tasks','avg_completion_s','avg_completion_censored_s','makespan_s','makespan_censored_s','energy_j','average_power_w','reward','queue_backlog','unfinished_tasks','discounted_return','power_cost','queue_cost','critical_cost','shaping','base_cost','mean_base_cost','decision_ms']
 per=[]
 for method,seed in sorted({(r['method'],r['seed']) for r in rows}):
  rs=[r for r in rows if (r['method'],r['seed'])==(method,seed)]
  r=dict(method=method,seed=seed,workflows=len(rs),incomplete_workflows=sum(1-v['completed_workflow'] for v in rs),unfinished_tasks_total=sum(v['unfinished_tasks'] for v in rs))
  for k in metrics:
   vs=[v[k] for v in rs if v[k] is not None];r[k]=statistics.mean(vs) if vs else None
  per.append(r)
 summary=[]
 for method in sorted({r['method'] for r in per}):
  rs=[r for r in per if r['method']==method];r=dict(method=method,seeds=len(rs),incomplete_workflows=sum(v['incomplete_workflows'] for v in rs),unfinished_tasks_total=sum(v['unfinished_tasks_total'] for v in rs))
  for k in metrics:
   vs=[v[k] for v in rs if v[k] is not None];r[k+'_mean']=statistics.mean(vs) if vs else None;r[k+'_sample_sd']=statistics.stdev(vs) if len(vs)>1 else None
  summary.append(r)
 return per,summary
def save(path,rows):
 with path.open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
 p=argparse.ArgumentParser(description='Evaluate archived fixed 5000-episode policies without learning.')
 p.add_argument('--methods',nargs='+',default=METHODS);p.add_argument('--seeds',nargs='+',type=int,default=list(range(5)))
 p.add_argument('--instances',type=int,default=100);p.add_argument('--start',type=int,default=130000000)
 p.add_argument('--out',type=Path,default=Path('runs')/time.strftime('evaluation_%Y%m%d_%H%M%S'))
 a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False);rows=[];cfg=config()
 for method in map(canonical,a.methods):
  for seed in a.seeds:
   agent=load_agent(method,seed,cfg)
   if agent is not None:
    from runtime import Environment
    agent.act(Environment(cfg).reset(70000000),evaluate=True)
   for i in range(a.instances):rows.append(rollout(method,seed,i,a.start+i,cfg,agent))
   print(method,seed,'complete',flush=True)
 per,summary=aggregate(rows)
 for n,v in [('workflows',rows),('per_seed',per),('summary',summary)]:save(a.out/(n+'.csv'),v)
 (a.out/'EVALUATION.json').write_text(json.dumps(dict(methods=list(map(canonical,a.methods)),seeds=a.seeds,instances=a.instances,start=a.start,learning=False,exploration=False,only_fixed_final_models=True),indent=2))
if __name__=='__main__':main()
