"""Fresh training with original update calls and instance-seed schedule."""
import argparse,csv,json,time
from pathlib import Path
import numpy as np
import torch
from runtime import METHODS,SEARCH,canonical,config,make_agent,Environment
def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--method',default='main');p.add_argument('--seed',type=int,default=0)
 p.add_argument('--episodes',type=int,default=5000);p.add_argument('--out',type=Path,required=True)
 a=p.parse_args();method=canonical(a.method)
 if method in SEARCH:p.error('Search methods have no training episodes. Use evaluate.py.')
 if a.episodes<1:p.error('Episodes must be positive.')
 a.out.mkdir(parents=True,exist_ok=False);cfg=config();env=Environment(cfg);agent=make_agent(method,a.seed,cfg)
 with (a.out/'training.csv').open('w',newline='',encoding='utf-8') as stream:
  writer=None
  for ep in range(a.episodes):
   s=env.reset(a.seed*100000+ep);losses=[];trajectory=[]
   while not env.done:
    if method=='hybrid_ppo':
     m,x,lp,v=agent.act(s);ns,r,done,_=env.step(m,x);trajectory.append((s,m,x,r,lp,v));loss=None
    else:
     m,x=agent.act(s);ns,r,done,_=env.step(m,x);loss=agent.learn((s,m,x,r,ns,done))
    if loss is not None:losses.append(loss)
    s=ns
   if method=='hybrid_ppo':losses.append(agent.learn_episode(trajectory))
   row=dict(seed=a.seed,episode=ep+1,**env.metrics(),loss=float(np.mean(losses)) if losses else None)
   if writer is None:writer=csv.DictWriter(stream,fieldnames=list(row));writer.writeheader()
   writer.writerow(row);stream.flush()
   if (ep+1)%25==0 or ep+1==a.episodes:print(method,a.seed,ep+1,flush=True)
 agent.save(a.out/f'{method}_{a.seed}_{a.episodes}.pt')
 (a.out/'TRAINING.json').write_text(json.dumps(dict(method=method,seed=a.seed,episodes=a.episodes,
  training_instances=f'{a.seed*100000}..{a.seed*100000+a.episodes-1}',config=cfg,
  saved_model='Final network weights only, not an optimizer/replay/RNG checkpoint.',
  continuation='Fresh training entry point. Does not implement full-checkpoint resume.'),indent=2))
if __name__=='__main__':main()
