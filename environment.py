"""Fixed-slot DAG simulator. Units: bits, cycles, seconds, watts, joules."""
import copy
import json
from pathlib import Path
import numpy as np


def load_config(path=None):
    return json.loads(Path(path or Path(__file__).with_name('config.json')).read_text())


class Environment:
    def __init__(self, config=None):
        self.c = config or load_config()
        c = self.c
        for key in ('tasks','nodes','slots'):
            if not isinstance(c[key],int) or c[key] < 1:
                raise ValueError(f'{key} must be a positive integer')
        for key in ('dt','bandwidth_hz','noise_psd_w_hz','local_kappa','edge_kappa','local_f_min','edge_f_max'):
            if not np.isfinite(c[key]) or c[key] <= 0:
                raise ValueError(f'{key} must be finite and positive')
        if not np.isfinite(c.get('queue_static_power_w',0.)) or c.get('queue_static_power_w',0.) < 0:
            raise ValueError('queue_static_power_w must be finite and nonnegative')
        if c['local_f_max'] < c['local_f_min']:
            raise ValueError('Invalid local frequency bounds')
        if not (0<c['channel_gain_min']<=c['channel_gain_max']):
            raise ValueError('Invalid channel gain bounds')
        edge_min=c.get('edge_node_f_min',0.)
        if edge_min < 0 or edge_min > c.get('edge_node_f_max',c['edge_f_max']):
            raise ValueError('Invalid edge frequency bounds')
        if c['edge_f_max'] < c['nodes']*edge_min:
            raise ValueError('Total edge capacity cannot support per-node frequency floor')
        self.reset(0)

    def reset(self, seed):
        c = self.c
        self.rng = np.random.default_rng(seed)
        k, n = c['tasks'], c['nodes']
        if not 0 <= c['edges'] <= k*(k-1)//2:
            raise ValueError('Impossible DAG edge count')
        order = self.rng.permutation(k)
        pairs = [(order[i], order[j]) for i in range(k) for j in range(i+1, k)]
        self.adj = np.zeros((k,k), dtype=bool)
        for idx in self.rng.choice(len(pairs), c['edges'], replace=False):
            self.adj[pairs[idx]] = True
        self.order = order
        self.bits = self.rng.uniform(8e5, 1.6e6, k)
        self.cycles = self.bits*self.rng.uniform(2e2, 2e3, k)
        self.owner = np.arange(k) % n
        self.deadline = np.zeros(k)
        self.critical = np.zeros(k, dtype=bool)
        lengths = np.zeros(k); parent = np.full(k, -1)
        for i in order:
            pred = np.flatnonzero(self.adj[:,i])
            self.deadline[i] = (max(self.deadline[pred]) if len(pred) else 0) + self.deadline_increment()
            if len(pred):
                parent[i] = pred[np.argmax(lengths[pred])]
                lengths[i] = lengths[parent[i]]
            lengths[i] += self.cycles[i]/c['local_f_max']
        i = int(np.argmax(lengths))
        while i >= 0:
            self.critical[i] = True
            i = parent[i]
        # Latest feasible finish under an optimistic no-contention edge
        # relaxation. A predecessor must leave one decision slot and the
        # child's minimum processing time before the child's latest finish.
        self.latest_finish=self.deadline.copy()
        edge_cap=c.get('edge_node_f_max',c['edge_f_max'])
        for i in reversed(order):
            for child in np.flatnonzero(self.adj[i]):
                self.latest_finish[i]=min(self.latest_finish[i],
                    self.latest_finish[child]-c['dt']-self.cycles[child]/edge_cap)
        self.status = np.zeros(k, dtype=int) # 0 unassigned, 1 queued/running, 2 completed
        self.location = np.full(k, -1)
        self.remaining = self.cycles.copy()
        self.tx_remaining = self.bits.copy()
        self.finish = np.full(k, np.nan)
        self.start = np.full(k, np.nan)
        self.local_queues = [[] for _ in range(n)]
        self.edge_queue = []
        self.t = 0; self.energy = 0.; self.total_reward = 0.; self.backlogs = []
        # Exogenous channel path is pre-generated: action choices cannot change future randomness.
        self.gains = self.rng.uniform(c['channel_gain_min'], c['channel_gain_max'], (c['slots'], n))
        self.done = False
        return self.state()

    def deadline_increment(self):
        c=self.c
        if c.get('deadline_model','uniform')=='uniform':
            return self.rng.uniform(c['deadline_min_s'],c['deadline_max_s'])
        # Rejection sampling reproduces the old truncated-normal distribution without SciPy.
        while True:
            v=self.rng.normal(c.get('deadline_mean_s',4.),c.get('deadline_std_s',1.))
            if c['deadline_min_s'] <= v <= c['deadline_max_s']: return v

    def ready(self):
        return [int(i) for i in self.order if self.status[i] == 0 and np.all(self.status[self.adj[:,i]] == 2)]

    def partial_local_subset(self,owner,tasks):
        """Feasible local part of an indivisible ready-task set (paper m=2)."""
        if len(tasks)<2:return set()
        now=self.t*self.c['dt']
        queued=sum(self.remaining[i] for i in self.local_queues[owner])
        fmax=self.c['local_f_max']
        # If even maximum local frequency misses the deadline, do not force
        # this task into the local part of a mixed action.
        feasible=[i for i in tasks if now+(queued+self.remaining[i])/fmax <= self.latest_finish[i]]
        priority=sorted(feasible,key=lambda i:(bool(self.critical[i]),
            -(self.deadline[i]-now),self.remaining[i],i))
        return set(priority[:min(len(priority),max(1,len(tasks)//2))])

    def mode_mask(self):
        mask=np.zeros((self.c['nodes'],3),dtype=bool)
        mask[:,0]=True # no ready task -> canonical no-op mode 0
        ready=self.ready()
        for owner in range(self.c['nodes']):
            tasks=[i for i in ready if self.owner[i]==owner]
            count=len(tasks)
            if count:
                queued=sum(self.remaining[i] for i in self.local_queues[owner])
                elapsed=0.
                all_local_feasible=True
                for i in tasks:
                    elapsed+=self.remaining[i]/self.c['local_f_max']
                    if self.t*self.c['dt']+queued/self.c['local_f_max']+elapsed>self.latest_finish[i]:
                        all_local_feasible=False;break
                mask[owner,0]=all_local_feasible
            mask[owner,1]=count>=1
            mask[owner,2]=count>=2 and bool(self.partial_local_subset(owner,tasks))
        return mask

    def project_modes(self,modes):
        modes=np.asarray(modes,dtype=int).copy(); mask=self.mode_mask()
        for node,mode in enumerate(modes):
            if not mask[node,mode]:
                # An infeasible local or mixed action must not be projected
                # back to all-local when edge service is available.
                modes[node]=1 if mask[node,1] else 0
        return modes

    def state(self):
        c = self.c
        # Full DAG, task identities, remaining work and absolute deadlines preserve simulator state.
        queue_rank = np.zeros(c['tasks'])
        for queue in self.local_queues+[self.edge_queue]:
            for j,i in enumerate(queue): queue_rank[i] = (j+1)/c['tasks']
        priority = np.argsort(self.order)/c['tasks']
        task = np.column_stack((self.bits/1.6e6, self.cycles/3.2e9,
            self.deadline/(c['slots']*c['dt']), self.status/2,
            self.remaining/3.2e9, self.tx_remaining/1.6e6,
            (self.location+1)/2, self.owner/max(1,c['nodes']-1), self.critical,
            queue_rank, priority, np.nan_to_num(self.finish)/(c['slots']*c['dt'])))
        # Lossless edge-list representation avoids storing K^2 zeros in every replay item.
        edge_list = np.column_stack(np.nonzero(self.adj)).ravel()/max(1,c['tasks']-1)
        return np.concatenate(([self.t/c['slots']], self.gains[min(self.t,c['slots']-1)]/c['channel_gain_max'],
            task.ravel(), edge_list,self.mode_mask().ravel())).astype(np.float32)

    def physical(self, x):
        c = self.c
        x=np.asarray(x,dtype=float)
        if not np.all(np.isfinite(x)): raise ValueError('Non-finite power action')
        if x.size != 2*c['nodes']+1: raise ValueError('Expected 2N+1 continuous actions: per-node local/tx plus global edge power')
        x=np.clip(x,0,1)
        x=np.column_stack((x[:-1].reshape(c['nodes'],2),np.full(c['nodes'],x[-1])))
        local_p = c['local_kappa']*(c['local_f_min']**3 + x[:,0]*(c['local_f_max']**3-c['local_f_min']**3))
        freq = np.cbrt(local_p/c['local_kappa'])
        tx_p = c['tx_p_min'] + x[:,1]*(c['tx_p_max']-c['tx_p_min'])
        # Orthogonal fixed bandwidth partition; sum B_n = B_total.
        b = c['bandwidth_hz']/c['nodes']
        rate = b*np.log2(1+tx_p*self.gains[min(self.t,c['slots']-1)]/(c['noise_psd_w_hz']*b))
        return freq, tx_p, rate, x[:,2]

    def step(self, modes, x, apply_mask=True):
        if self.done: raise RuntimeError('Episode already ended')
        c = self.c; n = c['nodes']; dt = c['dt']; now = self.t*dt
        modes = np.asarray(modes, dtype=int)
        if modes.shape != (n,) or np.any((modes<0)|(modes>2)): raise ValueError('Invalid modes')
        if apply_mask: modes=self.project_modes(modes)
        freq, tx_p, rate, edge_fraction = self.physical(x)
        ready = self.ready()
        for owner in range(n):
            tasks = [i for i in ready if self.owner[i] == owner]
            local_subset = self.partial_local_subset(owner,tasks) if modes[owner]==2 else set()
            for j,i in enumerate(tasks):
                # Mode 2 partitions indivisible ready tasks, never splits a task's work.
                loc = int(modes[owner] == 1 or (modes[owner] == 2 and i not in local_subset))
                self.location[i] = loc; self.status[i] = 1
                if loc: self.edge_queue.append(i)
                else: self.local_queues[owner].append(i)
        energy = 0.; completed = []
        for owner, queue in enumerate(self.local_queues):
            budget = dt; elapsed = 0.
            while queue and budget > 1e-12:
                i = queue[0]
                if np.isnan(self.start[i]): self.start[i] = now+elapsed
                used = min(budget, self.remaining[i]/freq[owner])
                self.remaining[i] = max(0., self.remaining[i]-used*freq[owner])
                energy += c['local_kappa']*freq[owner]**3*used
                elapsed += used; budget -= used
                if self.remaining[i] < 1e-5:
                    self.finish[i] = now+elapsed; self.status[i] = 2; completed.append(i); queue.pop(0)
                else: break
        # One uplink per node. Edge arrivals carry their exact availability within this slot.
        availability = {}
        for owner in range(n):
            budget = dt; elapsed = 0.
            for i in self.edge_queue:
                if self.owner[i] != owner: continue
                if self.tx_remaining[i] <= 1e-7:
                    availability[i] = 0.; continue
                used = min(budget, self.tx_remaining[i]/rate[owner])
                self.tx_remaining[i] = max(0., self.tx_remaining[i]-used*rate[owner])
                energy += used*tx_p[owner]; elapsed += used; budget -= used
                if self.tx_remaining[i] <= 1e-7: availability[i] = elapsed
        active = [o for o in range(n) if any(self.owner[i] == o for i in availability)]
        # Static equal capacity shares among active node queues; each is controlled in [0, share].
        share = min(c['edge_f_max']/max(1,len(active)),c.get('edge_node_f_max',c['edge_f_max']))
        for owner in active:
            # Feasible dynamic-power interval, preserving paper 1--2 GHz active-node bounds.
            f_min=c.get('edge_node_f_min',0.)
            f = np.cbrt(f_min**3+edge_fraction[owner]*(share**3-f_min**3))
            if f <= 0: continue
            clock = 0.
            for i in list(self.edge_queue):
                if self.owner[i] != owner or i not in availability: continue
                clock = max(clock, availability[i])
                if clock >= dt: break
                if np.isnan(self.start[i]): self.start[i] = now+clock
                used = min(dt-clock, self.remaining[i]/f)
                self.remaining[i] = max(0., self.remaining[i]-used*f)
                # The last action controls total edge dynamic power; active shares sum to this budget.
                allocated_power=c['edge_kappa']*f**3
                energy += allocated_power*used; clock += used
                if self.remaining[i] < 1e-5:
                    self.finish[i] = now+clock; self.status[i] = 2; completed.append(i); self.edge_queue.remove(i)
                else: break
        queue_count=sum(map(len,self.local_queues))+len(self.edge_queue)
        queue_energy=c.get('queue_static_power_w',0.)*queue_count*dt
        energy += c['idle_power_w']*(n+1)*dt+queue_energy
        self.t += 1
        self.done = bool(np.all(self.status == 2) or self.t >= c['slots'])
        shaping_tasks = list(completed)
        if self.done: shaping_tasks += list(np.flatnonzero(self.status != 2))
        rs = []
        for i in shaping_tasks:
            end = self.finish[i] if self.status[i] == 2 else max(self.t*dt,self.deadline[i]+dt)
            delta = (end-self.deadline[i])/self.deadline[i]
            rs.append(-1-delta if delta>0 else -0.1*delta)
        # Sum / total workflow tasks, not completed-set mean: no task-count bias.
        shaping = sum(rs)/c['tasks']
        backlog = int(np.sum(self.status == 1))
        critical = float(np.any(self.critical & (self.status != 2)))
        edge_power_upper=c['edge_kappa']*min(c['edge_f_max']**3,n*c.get('edge_node_f_max',c['edge_f_max'])**3)
        pref = n*(c['local_kappa']*c['local_f_max']**3+c['tx_p_max'])+edge_power_upper+c['idle_power_w']*(n+1)+c.get('queue_static_power_w',0.)*c['tasks']
        cp = energy/dt/pref
        cd = backlog/c['tasks']+c['critical_weight']*critical
        reward = -c['w_power']*cp-c['w_delay']*cd+c['w_shaping']*shaping
        self.energy += energy; self.total_reward += reward; self.backlogs.append(backlog)
        return self.state(), float(reward), self.done, {'energy_j':energy,'power_cost':cp,'delay_cost':cd,'shaping':shaping,'executed_modes':modes.copy(),
            'edge_active_nodes':len(active),'edge_share_max_hz':share,
            'power_reference_w':pref,'raw_average_power_w':energy/dt,
            'queue_energy_j':queue_energy,
            'queued_tasks':backlog,'critical_unfinished':critical,
            'completed_this_slot':len(completed),'terminal_censored_tasks':len(shaping_tasks)-len(completed),
            'weighted_power_cost':c['w_power']*cp,'weighted_delay_cost':c['w_delay']*cd,
            'weighted_shaping':c['w_shaping']*shaping}

    def metrics(self):
        complete = self.status == 2
        ontime = complete & (self.finish <= self.deadline)
        return {'dvr':float(1-ontime.mean()), 'completion_rate':float(complete.mean()),
            'avg_completion_s':float(np.nanmean(self.finish)) if complete.any() else None,
            'makespan_s':float(max(self.finish)) if complete.all() else None,
            'energy_j':self.energy, 'average_power_w':self.energy/(self.t*self.c['dt']),
            'queue_backlog':float(np.mean(self.backlogs)), 'reward':self.total_reward,
            'unfinished_tasks':int(np.sum(~complete))}

    def clone(self):
        return copy.deepcopy(self)
