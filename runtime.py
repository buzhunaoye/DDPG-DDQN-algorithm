"""Portable entry points around byte-identical archived algorithm sources."""
from pathlib import Path
import sys
sys.dont_write_bytecode=True
import importlib.util,json,hashlib
import numpy as np
import torch
torch.set_num_threads(1)
ROOT=Path(__file__).resolve().parent
METHODS=['B_hybrid','C_ddpg_dqn','ddpg_only','dqn_fixed','ddqn_fixed','pdqn','hybrid_ppo','GA','PSO','ACO']
SEARCH=METHODS[-3:]
ALIASES={'main':'B_hybrid','ddpg_ddqn':'B_hybrid','ddpg_dqn':'C_ddpg_dqn','ddpg':'ddpg_only','dqn':'dqn_fixed','ddqn':'ddqn_fixed','ppo':'hybrid_ppo'}
def canonical(name):
 name=ALIASES.get(name,name)
 if name not in METHODS:raise ValueError(f'Unknown method {name}')
 return name
def module(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
envmod=module('release_environment',ROOT/'source/seismic_paper_v16/environment.py')
variants=module('release_variants',ROOT/'source/b_matched_ablation_5000_2026-10-19/agents.py')
sota=module('release_sota',ROOT/'source/sota_comparison/agents.py')
searchmod=module('release_search',ROOT/'source/seismic_paper_v15/baselines.py')
Environment=envmod.Environment
def config():return json.loads((ROOT/'configs/experiment.json').read_text())
def make_agent(method,seed,cfg=None):
 method=canonical(method);env=Environment(cfg or config())
 if method in SEARCH:return None
 if method in METHODS[:2]:return variants.matched.Agent(env,seed,'doubleq_same_power' if method=='B_hybrid' else 'singleq_same_power')
 if method in variants.VARIANTS:return variants.VARIANTS[method](env,seed)
 return sota.AGENTS[method](env,seed)
def load_agent(method,seed,cfg=None):
 method=canonical(method);a=make_agent(method,seed,cfg)
 if a is None:return None
 p=ROOT/f'models/{method}/seed_{seed}.pt'
 seals=json.loads((ROOT/'FROZEN_FILES.json').read_text())
 assert hashlib.sha256(p.read_bytes()).hexdigest()==seals[p.relative_to(ROOT).as_posix()]
 d=torch.load(p,map_location='cpu',weights_only=False)
 assert d['config']==(cfg or config())
 if method=='hybrid_ppo':a.policy.load_state_dict(d['policy'])
 elif method=='pdqn':
  for k in ['actor','q','target_actor','target_q']:getattr(a,k).load_state_dict(d[k])
 else:
  assert a.variant==d['variant']
  for k,v in [('actor','actor'),('critic','critic'),('target_actor','ta'),('target_critic','tq')]:getattr(a,v).load_state_dict(d[k])
 for v in vars(a).values():
  if isinstance(v,torch.nn.Module):v.eval()
 return a
def digest(a):
 if a is None:return None
 h=hashlib.sha256()
 for key,m in sorted(vars(a).items()):
  if isinstance(m,torch.nn.Module):
   for n,t in sorted(m.state_dict().items()):h.update((key+n).encode());h.update(t.detach().cpu().numpy().tobytes())
 return h.hexdigest()
def rollout(method,seed,index,instance,cfg=None,agent=None):
 import time
 method=canonical(method);cfg=cfg or config();env=Environment(cfg);state=env.reset(instance)
 h=hashlib.sha256()
 for k in ['adj','bits','cycles','owner','deadline','gains']:h.update(k.encode());h.update(getattr(env,k).tobytes())
 if method in SEARCH:search=searchmod.SearchAgent(method,cfg['nodes'],seed*1000+index,24)
 else:
  if agent is None:agent=load_agent(method,seed,cfg)
  before=digest(agent)
 timings=[];sums=np.zeros(4);discounted=0.
 while not env.done:
  start=time.perf_counter_ns()
  m,x=search.act(env) if method in SEARCH else agent.act(state,evaluate=True)[:2]
  timings.append((time.perf_counter_ns()-start)/1e6)
  assert np.isfinite(x).all() and ((x>=0)&(x<=1)).all()
  assert all(env.mode_mask()[n,int(m[n])] for n in range(cfg['nodes']))
  state,r,_,info=env.step(m,x)
  c=np.array([info['weighted_power_cost'],cfg['w_delay']*info['queued_tasks']/cfg['tasks'],cfg['w_delay']*cfg['critical_weight']*info['critical_unfinished'],info['weighted_shaping']])
  assert np.isclose(r,-c[:3].sum()+c[3],atol=1e-10)
  sums+=c;discounted+=cfg['gamma']**(env.t-1)*r
 row=dict(method=method,seed=seed,instance_seed=instance,instance_sha256=h.hexdigest(),**env.metrics(),
  avg_completion_censored_s=float(np.where(env.status==2,env.finish,cfg['slots']*cfg['dt']).mean()),
  makespan_censored_s=float(max(np.where(env.status==2,env.finish,cfg['slots']*cfg['dt']))),
  on_time_rate=float(1-env.metrics()['dvr']),completed_tasks=int(np.sum(env.status==2)),
  completed_workflow=int(np.all(env.status==2)),discounted_return=float(discounted),slots=env.t,
  power_cost=float(sums[0]),queue_cost=float(sums[1]),critical_cost=float(sums[2]),shaping=float(sums[3]),
  base_cost=float(sums[:3].sum()),mean_base_cost=float(sums[:3].sum()/env.t),decision_ms=float(np.mean(timings)))
 if agent is not None:
  assert before==digest(agent)
  assert getattr(agent,'steps',0)==0
  if hasattr(agent,'buffer'):assert len(agent.buffer)==0
 assert np.isclose(row['reward'],-row['base_cost']+row['shaping'],atol=1e-9)
 return row
