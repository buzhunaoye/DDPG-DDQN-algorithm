"""Hybrid actor / mode-conditioned Q critic; online-select, target-evaluate."""
from collections import deque
import copy
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


class Actor(nn.Module):
    def __init__(self,s,n,h):
        super().__init__(); self.net=nn.Sequential(nn.Linear(s,h),nn.ReLU(),nn.Linear(h,h),nn.ReLU(),nn.Linear(h,2*n+1),nn.Sigmoid())
    def forward(self,s): return self.net(s)


class Critic(nn.Module):
    def __init__(self,s,n,h):
        super().__init__()
        # Every power enters a smooth nonlinear action embedding. Squared
        # features expose curvature without imposing a monotone power slope.
        self.state_net=nn.Sequential(nn.Linear(s+3*n,h),nn.SiLU())
        self.action_net=nn.Sequential(nn.Linear(2*(2*n+1),h),nn.SiLU())
        self.value_net=nn.Sequential(nn.Linear(2*h,h),nn.SiLU(),nn.Linear(h,1))

    def forward(self,s,m,x):
        context=self.state_net(torch.cat((s,F.one_hot(m,3).float().flatten(1)),1))
        action=self.action_net(torch.cat((x,x.square()),1))
        return self.value_net(torch.cat((context,action),1))


class Agent:
    def __init__(self,env,seed=0,variant='hybrid'):
        self.c=env.c; self.n=env.c['nodes']; self.variant=variant
        self.rng=np.random.default_rng(seed); torch.manual_seed(seed)
        h=self.c['hidden']; s=len(env.state())
        self.actor=Actor(s,self.n,h); self.critic=Critic(s,self.n,h)
        self.ta=copy.deepcopy(self.actor); self.tq=copy.deepcopy(self.critic)
        self.ao=torch.optim.Adam(self.actor.parameters(),lr=self.c['actor_lr'])
        self.qo=torch.optim.Adam(self.critic.parameters(),lr=self.c['critic_lr'])
        self.buffer=deque(maxlen=self.c['buffer_size']); self.steps=0

    def powers(self,s,target=False):
        if self.variant=='fixed': return torch.full((len(s),2*self.n+1),0.5)
        if self.variant=='maxpower': return torch.ones((len(s),2*self.n+1))
        return (self.ta if target else self.actor)(s)

    def select(self,s,x,critic=None):
        critic=critic or self.critic
        m=torch.zeros((len(s),self.n),dtype=torch.long)
        mask=s[:,-3*self.n:].reshape(len(s),self.n,3)>0.5
        # One coordinate sweep matches Algorithm 1; approximate, not global argmax.
        for node in range(self.n):
            candidates=[]
            for mode in range(3):
                candidate=m.clone(); candidate[:,node]=mode
                value=critic(s,candidate,x).squeeze(1)
                candidates.append(value.masked_fill(~mask[:,node,mode],-1e9))
            m[:,node]=torch.stack(candidates,1).argmax(1)
        return m

    def act(self,state,evaluate=False):
        with torch.no_grad():
            s=torch.from_numpy(state).unsqueeze(0); x=self.powers(s)
            if not evaluate and self.variant not in ('fixed','maxpower'):
                x=(x+torch.from_numpy(self.rng.normal(0,self.c['noise'],x.shape).astype(np.float32))).clamp(0,1)
                # Cover the feasible edge-power interval during training. The
                # previous actor saturated at zero, leaving its critic with
                # too few high-power transitions to learn the delay tradeoff.
                progress=min(1.,self.steps/self.c.get('edge_explore_decay_steps',20000))
                p=self.c.get('edge_explore_start',.3)*(1-progress)+self.c.get('edge_explore_finish',.05)*progress
                if self.rng.random()<p:
                    x[0,-1]=float(self.rng.uniform(0,1))
            m=self.select(s,x).numpy()[0]
            if not evaluate:
                eps=max(self.c.get('epsilon_finish',.05),self.c.get('epsilon_start',1.)-
                    self.steps/self.c.get('epsilon_decay_steps',20000))
                mask=self.rng.random(self.n)<eps
                feasible=state[-3*self.n:].reshape(self.n,3)>0.5
                for node in np.flatnonzero(mask): m[node]=self.rng.choice(np.flatnonzero(feasible[node]))
                self.steps+=1
            return m,x.numpy()[0]

    def learn(self,transition):
        self.buffer.append(transition)
        b=self.c['batch_size']
        if len(self.buffer)<b: return None
        samples=[self.buffer[i] for i in self.rng.choice(len(self.buffer),b,replace=False)]
        s,m,x,r,ns,d=zip(*samples)
        s=torch.tensor(np.array(s)); ns=torch.tensor(np.array(ns)); m=torch.tensor(np.array(m),dtype=torch.long)
        x=torch.tensor(np.array(x),dtype=torch.float32); r=torch.tensor(r,dtype=torch.float32).unsqueeze(1)
        done=torch.tensor(d,dtype=torch.float32).unsqueeze(1)
        target=self.td_target(ns,r,done)
        loss=F.mse_loss(self.critic(s,m,x),target)
        self.qo.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(self.critic.parameters(),10); self.qo.step()
        if self.variant not in ('fixed','maxpower'):
            for p in self.critic.parameters(): p.requires_grad_(False)
            ax=self.actor(s)
            with torch.no_grad(): am=self.select(s,ax.detach())
            aloss=-self.critic(s,am,ax).mean()
            self.ao.zero_grad(); aloss.backward(); nn.utils.clip_grad_norm_(self.actor.parameters(),10); self.ao.step()
            for p in self.critic.parameters(): p.requires_grad_(True)
        with torch.no_grad():
            for online,targetnet in ((self.actor,self.ta),(self.critic,self.tq)):
                for p,q in zip(online.parameters(),targetnet.parameters()): q.lerp_(p,self.c['tau'])
        if not torch.isfinite(loss): raise FloatingPointError('Nonfinite loss')
        return float(loss.detach())

    @torch.no_grad()
    def td_target(self,ns,r,done):
        if self.variant=='singleq':
            nx=self.powers(ns,True); nm=self.select(ns,nx,self.tq)
        else:
            nm=self.select(ns,self.powers(ns)); nx=self.powers(ns,True)
        return r+self.c['gamma']*(1-done)*self.tq(ns,nm,nx)

    def save(self,path):
        torch.save({'actor':self.actor.state_dict(),'critic':self.critic.state_dict(),
            'target_actor':self.ta.state_dict(),'target_critic':self.tq.state_dict(),
            'config':self.c,'variant':self.variant},path)
