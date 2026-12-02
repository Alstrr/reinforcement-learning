# ЛР 11. pip install torch gymnasium numpy matplotlib
LAB_NUMBER=11
"""Самостоятельный DQN на PyTorch. Готовые RL-агенты не используются."""
from pathlib import Path
from copy import deepcopy
import argparse
import json
import csv
import time
import numpy as np
import gymnasium as gym
import torch
from torch import nn

SEEDS = [20261123, 20261124, 20261125, 20261126, 20261127]


class QNetwork(nn.Module):
    def __init__(self, obs=4, actions=2, hidden=(64, 64), dueling="none"):
        super().__init__()
        self.dueling = dueling
        layers, width = [], obs
        for size in hidden:
            layers.extend([nn.Linear(width, size), nn.ReLU()])
            width = size
        self.body = nn.Sequential(*layers)
        if dueling == "none":
            self.head = nn.Linear(width, actions)
        else:
            self.value = nn.Linear(width, 1)
            self.advantage = nn.Linear(width, actions)

    def components(self, s):
        z = self.body(s)
        v, raw = self.value(z), self.advantage(z)
        if self.dueling == "mean":
            a = raw - raw.mean(dim=-1, keepdim=True)
        elif self.dueling == "max":
            a = raw - raw.max(dim=-1, keepdim=True).values
        else:
            a = raw
        return v, a, raw

    def forward(self, s):
        if self.dueling == "none":
            return self.head(self.body(s))
        v, a, _ = self.components(s)
        return v + a


class ReplayBuffer:
    def __init__(self, capacity, obs, seed):
        self.capacity, self.pos, self.size = capacity, 0, 0
        self.s = np.empty((capacity, obs), np.float32)
        self.sn = np.empty_like(self.s)
        self.a = np.empty(capacity, np.int64)
        self.r = np.empty(capacity, np.float32)
        self.done = np.empty(capacity, np.float32)
        self.discount = np.empty(capacity, np.float32)
        self.duration = np.empty(capacity, np.int64)
        self.rng = np.random.default_rng(seed)

    def add(self, s, a, r, sn, terminated, discount=.99, duration=1):
        i = self.pos
        self.s[i], self.a[i], self.r[i] = s, a, r
        self.sn[i], self.done[i], self.discount[i] = sn, terminated, discount
        self.duration[i] = duration
        self.pos = (i+1) % self.capacity
        self.size = min(self.size+1, self.capacity)

    def batch(self, size):
        # С возвращением: каждый индекс имеет одинаковую вероятность.
        ix = self.rng.integers(self.size, size=size)
        return tuple(torch.from_numpy(x[ix]) for x in
                     (self.s, self.a, self.r, self.sn, self.done, self.discount))


class DQN:
    def __init__(self, obs=4, actions=2, seed=0, hidden=(64, 64),
                 lr=.001, dueling="none", double=False, capacity=50000,
                 target_period=500, tau=0., detach=True):
        self.net = QNetwork(obs, actions, hidden, dueling)
        self.target = deepcopy(self.net)
        self.target.requires_grad_(False)
        self.opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        self.replay = ReplayBuffer(capacity, obs, seed+7)
        self.rng = np.random.default_rng(seed)
        self.actions, self.updates = actions, 0
        self.period, self.tau = target_period, tau
        self.double, self.detach = double, detach
        self.last = np.zeros(9)

    def action(self, state, epsilon):
        if epsilon and self.rng.random() < epsilon:
            return int(self.rng.integers(self.actions))
        with torch.no_grad():
            return int(self.net(torch.as_tensor(state).unsqueeze(0)).argmax(1))

    def loss(self, batch):
        s, a, r, sn, done, discount = batch
        all_q = self.net(s)
        pred = all_q.gather(1, a[:, None]).squeeze(1)
        def bootstrap():
            source = self.target if self.period or self.tau else self.net
            nxt = source(sn)
            if self.double:
                indices = self.net(sn).argmax(1)
                return nxt.gather(1, indices[:, None]).squeeze(1)
            return nxt.max(1).values
        if self.detach:
            with torch.no_grad():
                future = bootstrap()
        else:
            future = bootstrap()
        y = r + discount*(1-done)*future
        assert pred.shape == y.shape == r.shape
        return ((pred-y)**2).mean(), all_q, y

    def update(self, batch, diagnostic=False):
        self.opt.zero_grad(set_to_none=True)
        loss, q, y = self.loss(batch)
        if not torch.isfinite(loss):
            raise FloatingPointError("Нечисловая MSE")
        loss.backward()
        grad = (sum(float((p.grad**2).sum()) for p in self.net.parameters()
                    if p.grad is not None)**.5) if diagnostic else 0.
        self.opt.step()
        self.updates += 1
        if self.tau:
            with torch.no_grad():
                for target, main in zip(self.target.parameters(), self.net.parameters()):
                    target.lerp_(main, self.tau)
        elif self.period and self.updates % self.period == 0:
            self.target.load_state_dict(self.net.state_dict())
        if diagnostic:
            v = a = raw = 0.
            if self.net.dueling != "none":
                with torch.no_grad():
                    vv, aa, rr = self.net.components(batch[0])
                    v, a, raw = float(vv.mean()), float(aa.mean()), float(rr.mean())
            self.last = np.array([float(loss.detach()), float(q.detach().mean()),
                                  float(q.detach().max()), grad, float(y.detach().mean()),
                                  v, a, raw, float(q.detach().max(1).values.mean())])
        return float(q.detach().max())


def evaluate(agent, seed, episodes=10):
    env = gym.make("CartPole-v1")
    rewards, returns, predictions = [], [], []
    for k in range(episodes):
        s, _ = env.reset(seed=seed+k)
        with torch.no_grad():
            predictions.append(float(agent.net(torch.as_tensor(s)[None]).max()))
        for t in range(500):
            s, _, term, trunc, _ = env.step(agent.action(s, 0.))
            if term or trunc:
                break
        rewards.append(t+1)
        returns.append((1-.99**(t+1))/.01)
    env.close()
    return np.mean(rewards), np.mean(returns), np.mean(predictions)


def cartpole_run(cfg, seed, output):
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.use_deterministic_algorithms(True)
    path = Path(output)
    if path.exists():
        return str(path)
    env = gym.make("CartPole-v1")
    agent = DQN(seed=seed, hidden=tuple(cfg.get("hidden", [64, 64])),
                lr=cfg.get("lr", .001), dueling=cfg.get("dueling", "none"),
                double=cfg.get("double", False), capacity=cfg.get("capacity", 50000),
                target_period=cfg.get("period", 0), tau=cfg.get("tau", 0.),
                detach=cfg.get("detach", True))
    with torch.no_grad():
        probes = torch.from_numpy(np.random.default_rng(seed).normal(0, .1, (100,4)).astype(np.float32))
        initial = agent.net(probes).numpy().copy()
    episodes = cfg.get("episodes", 600)
    rewards, diagnostics, evaluations = [], [], []
    rolling, steps, peakq, confirmed = [], 0, -np.inf, None
    seq = []
    source = cfg.get("source", "online")
    starts = 1000 if source == "replay" else 0
    s, _ = env.reset(seed=seed)
    started = time.time()
    for ep in range(episodes):
        total = 0
        for _ in range(500):
            eps = 1 - .95*min(steps/10000, 1)
            a = agent.action(s, eps)
            sn, r, term, trunc, _ = env.step(a)
            steps += 1
            total += r
            transition = (s, a, r, sn, term, .99)
            batch = None
            if source == "replay":
                agent.replay.add(*transition)
                if agent.replay.size >= starts:
                    batch = agent.replay.batch(64)
            elif source in ("sequence", "shuffle"):
                seq.append(transition)
                if len(seq) == 32:
                    order = np.arange(32)
                    if source == "shuffle":
                        order = agent.replay.rng.permutation(32)
                    batch = tuple(torch.from_numpy(np.asarray([seq[i][j] for i in order],
                                  dtype=np.int64 if j == 1 else np.float32)) for j in range(6))
                    seq.clear()
            else:
                batch = tuple(torch.from_numpy(np.asarray([x],dtype=np.int64 if i == 1 else np.float32))
                              for i,x in enumerate(transition))
            if batch is not None:
                diagnostic = agent.updates % 20 == 0
                qmax = agent.update(batch, diagnostic)
                peakq = max(peakq, qmax)
                if diagnostic:
                    diagnostics.append([steps, *agent.last])
            s = sn
            if term or trunc:
                break
        rewards.append([steps, total])
        if (ep+1) % 100 == 0:
            print(path.stem, 'progress', ep+1, steps, flush=True)
        if (ep+1) % 20 == 0:
            result = evaluate(agent, seed+100000)
            evaluations.append([steps, ep+1, *result])
            if cfg.get("confirm") and result[0] >= 475:
                validation = evaluate(agent, seed+200000, episodes=100)
                if validation[0] >= 475:
                    confirmed = [ep+1, steps, *validation]
                    break
        s, _ = env.reset()
    final = evaluate(agent, seed+300000, episodes=100)
    states = np.array([[0,0,0,0],[0,0,.18,0],[0,0,-.12,.5]],np.float32)
    with torch.no_grad():
        decomposition = None
        if agent.net.dueling != "none":
            decomposition = [x.numpy().tolist() for x in agent.net.components(torch.from_numpy(states))]
    path.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(path, rewards=np.array(rewards), diagnostic=np.array(diagnostics),
                        evaluation=np.array(evaluations), initial=initial, final=np.array(final),
                        peakq=peakq, seconds=time.time()-started)
    torch.save(agent.net.state_dict(),path.with_suffix('.pt'))
    meta=dict(config=cfg,seed=seed,confirmed=confirmed,decomposition=decomposition,
              parameters=sum(p.numel() for p in agent.net.parameters()),
              steps=steps,episodes=len(rewards),seconds=time.time()-started)
    path.with_suffix('.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    env.close()
    print(path.stem, len(rewards), steps, round(final[0],1),
          f'{time.time()-started:.0f}s',flush=True)
    return str(path)

def plan10():
    base = dict(source='online', period=0, episodes=500)
    p = {'online':base, 'batch32':dict(base,source='sequence'),
         'shuffle32':dict(base,source='shuffle')}
    for k in (100,500,1000):
        p[f'target{k}']=dict(base,period=k)
    for lr in (.01,.001,.0001):
        for hidden in ([32],[64,64],[256,256]):
            if lr == .001 and hidden == [64,64]:
                continue
            p[f'lr{lr}_h'+ '-'.join(map(str,hidden))]=dict(base,lr=lr,hidden=hidden)
    p['no_detach']=dict(base,detach=False,episodes=100)
    return p


def plan11():
    base=dict(source='replay',period=500,episodes=600)
    p={'dqn':base, 'naive':dict(base,source='online',period=0),
       'replay_only':dict(base,period=0), 'target_only':dict(base,source='online')}
    for c in (1,50,200,2000,10000):
        p[f'period{c}']=dict(base,period=c)
    for n in (1000,10000,200000):
        p[f'buffer{n}']=dict(base,capacity=n)
    for tau in (.001,.005,.01):
        p[f'soft{tau}']=dict(base,period=0,tau=tau)
    p['double']=dict(base,double=True)
    p['dueling']=dict(base,dueling='mean')
    p['dueling_double']=dict(base,dueling='mean',double=True)
    p['dueling_max']=dict(base,dueling='max')
    p['dueling_raw']=dict(base,dueling='raw',episodes=200)
    for lr in (.01,.0001):
        p[f'dqn_lr{lr}']=dict(base,lr=lr)
        p[f'dueling_double_lr{lr}']=dict(base,lr=lr,dueling='mean',double=True)
    p['confirmation']=dict(base,episodes=1000,confirm=True)
    return p


def main():
    from concurrent.futures import ProcessPoolExecutor, as_completed
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--only',default='')
    parser.add_argument('--seed',type=int)
    args=parser.parse_args()
    plan=plan10() if LAB_NUMBER == 10 else plan11()
    out=Path(__file__).resolve().parent/'results'
    tasks=[]
    for name,cfg in plan.items():
        if args.only and name not in args.only.split(','):
            continue
        for seed in ([args.seed] if args.seed else SEEDS):
            tasks.append((cfg,seed,str(out/f'{name}_{seed}.npz')))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs=[pool.submit(cartpole_run,*task) for task in tasks]
        for f in as_completed(jobs):
            f.result()
    (out/'plan.json').write_text(json.dumps(plan,indent=2),encoding='utf-8')
    make_plots()
    print('Все выбранные прогоны завершены.',flush=True)




def make_plots():
    global plt
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9})
    plots11()

def load(n):
    path=Path(__file__).resolve().parent
    import importlib.util
    spec=importlib.util.spec_from_file_location(f'm{n}',next(path.glob(f'lab{n}_*.py')))
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    plan=getattr(m,f'plan{n}')()
    allruns={}
    for name,cfg in plan.items():
        files=[path/'results'/f'{name}_{s}.npz' for s in SEEDS]
        if all(f.exists() for f in files):
            allruns[name]=[dict(np.load(f)) for f in files]
    return path/'results',plan,allruns

def aggregate(ax,runs,key='evaluation',col=2,label=None,log=False):
    arrays=[]
    for z in runs:
        a=z[key]
        if key=='rewards':
            if len(a)<20:continue
            a=np.column_stack([a[19:,0],np.convolve(a[:,1],np.ones(20)/20,'valid')])
            c=1
        else:c=col
        arrays.append((a[:,0],a[:,c]))
    if not arrays:return
    left=max(a[0][0] for a in arrays);right=min(a[0][-1] for a in arrays)
    x=np.linspace(left,right,300)
    y=np.array([np.interp(x,t,v) for t,v in arrays])
    med=np.median(y,0);lo,hi=np.quantile(y,[.25,.75],axis=0)
    line,=ax.plot(x,np.maximum(med,1e-10) if log else med,label=label)
    ax.fill_between(x,np.maximum(lo,1e-10) if log else lo,
                    np.maximum(hi,1e-10) if log else hi,color=line.get_color(),alpha=.16)
    ax.set_xlabel('Шаг среды');ax.grid(alpha=.2)
    if log:ax.set_yscale('log')

def save(fig,out,name):
    fig.tight_layout();fig.savefig(out/(name+'.png'),dpi=170);plt.close(fig)

def summary_cart(n):
    out,plan,data=load(n)
    summary={}
    for name,runs in data.items():
        rows=[]
        for seed,z in zip(SEEDS,runs):
            r=z['rewards'][:,1]
            smooth=np.convolve(r,np.ones(20)/20,'valid')
            peak=np.maximum.accumulate(smooth)
            collapse=bool(np.any((peak>=100)&(smooth<.5*peak)))
            ev=z['evaluation'];hits=np.flatnonzero(ev[:,2]>=475)
            meta=json.loads((out/f'{name}_{seed}.json').read_text(encoding='utf-8'))
            rows.append(dict(seed=seed,peak_reward=float(r.max()),last100=float(r[-100:].mean()),
                             collapse=collapse,peak_q=float(z['peakq']),
                             eval_final=float(z['final'][0]),mc=float(z['final'][1]),
                             predicted=float(z['final'][2]),
                             bias_pct=float(100*(z['final'][2]-z['final'][1])/z['final'][1]),
                             first475=int(ev[hits[0],0]) if len(hits) else None,
                             confirmed=meta['confirmed'],steps=meta['steps'],
                             variance100=float(r[-100:].var()),parameters=meta['parameters']))
        summary[name]=dict(config=plan[name],runs=rows,
            final_median=float(np.median([r['eval_final'] for r in rows])),
            final_iqr=np.quantile([r['eval_final'] for r in rows],[.25,.75]).tolist(),
            training_last100=float(np.median([r['last100'] for r in rows])),
            collapse_fraction=float(np.mean([r['collapse'] for r in rows])),
            max_q=float(max(r['peak_q'] for r in rows)),
            solved_fraction=float(np.mean([r['first475'] is not None for r in rows])),
            bias_pct_median=float(np.median([r['bias_pct'] for r in rows])))
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    with (out/'summary.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f);w.writerow(['name','final_median','q25','q75','training_last100','collapse_fraction','max_q','first475_fraction','paired_bias_pct'])
        for name,s in summary.items():
            w.writerow([name,s['final_median'],*s['final_iqr'],s['training_last100'],s['collapse_fraction'],s['max_q'],s['solved_fraction'],s['bias_pct_median']])
    return out,plan,data,summary

def plots11():
    out,plan,data,summary=summary_cart(11)
    period_candidates=['period1','period50','period200','dqn','period2000','period10000']
    available=[n for n in period_candidates if n in summary]
    def ranking(n):
        times=[r['first475'] for r in summary[n]['runs'] if r['first475'] is not None]
        return (-len(times),float(np.median(times)) if times else float('inf'))
    best_period=min(available,key=ranking) if available else 'dqn'
    groups=[(['naive','replay_only','target_only','dqn'],'ablation'),
            (['dqn','double','dueling','dueling_double'],'four_versions'),
            ([best_period,'soft0.001','soft0.005','soft0.01'],'soft'),
            (['dueling','dueling_max'],'normalization'),
            (['dqn','buffer1000','buffer10000','buffer200000'],'buffers')]
    for names,filename in groups:
        fig,ax=plt.subplots(figsize=(9,4))
        for name in names:
            if name in data:aggregate(ax,data[name],label=name)
        ax.axhline(475,color='black',ls='--');ax.set_ylabel('Оценочная награда, ε=0')
        ax.legend();save(fig,out,filename)
    if 'confirmation' in data:
        fig,ax=plt.subplots(figsize=(9,4))
        for seed,z in zip(SEEDS,data['confirmation']):
            a=z['evaluation'];ax.plot(a[:,0],a[:,2],label=str(seed))
        ax.axhline(475,color='black',ls='--',label='475');ax.set(xlabel='Шаг среды',ylabel='Оценочная награда')
        ax.legend(fontsize=8);ax.grid(alpha=.2);save(fig,out,'confirmation')
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for name,ax in zip(('dqn','double'),axes):
        if name not in data:continue
        aggregate(ax,data[name],'diagnostic',9 if all(z['diagnostic'].shape[1]>9 for z in data[name]) else 3,label='Среднее max Q на батче')
        aggregate(ax,data[name],'evaluation',3,label='MC стартового состояния')
        aggregate(ax,data[name],'evaluation',4,label='Q стартового состояния')
        ax.set_title(name);ax.set_ylabel('Дисконтированная ценность');ax.legend(fontsize=7)
    save(fig,out,'overestimation')
    if 'dueling_raw' in data:
        fig,ax=plt.subplots(figsize=(9,4))
        for col,label in ((6,'V'),(8,'Среднее сырое A'),(2,'Среднее Q')):
            aggregate(ax,data['dueling_raw'],'diagnostic',col,label=label)
        ax.set_ylabel('Компоненты без нормировки');ax.legend();save(fig,out,'raw_dueling')
    if all(n in data for n in ('dqn','double','dueling','dueling_double')):
        fig,axes=plt.subplots(2,2,figsize=(10,7))
        for name,ax in zip(('dqn','double','dueling','dueling_double'),axes.flat):
            for seed,z in zip(SEEDS,data[name]):
                a=z['evaluation'];ax.plot(a[:,0],a[:,2],label=str(seed),alpha=.7)
            ax.set_title(name);ax.set_xlabel('Шаг среды');ax.axhline(475,color='black',ls='--')
        axes[0,0].legend(fontsize=6);save(fig,out,'individual')
    names=['period1','period50','period200','dqn','period2000','period10000']
    if all(x in summary for x in names):
        fig,axes=plt.subplots(1,2,figsize=(10,4))
        for i,name in enumerate(names):
            times=[r['first475'] for r in summary[name]['runs'] if r['first475'] is not None]
            if times:axes[0].scatter([i]*len(times),times,alpha=.6)
        for ax in axes:ax.set_xticks(range(6),['1','50','200','500','2000','10000']);ax.set_xlabel('Период C')
        axes[0].set_ylabel('Шаги до 475, только достигшие')
        axes[1].bar(range(6),[summary[x]['solved_fraction'] for x in names]);axes[1].set_ylabel('Доля достигших порога')
        save(fig,out,'periods')
    fig,ax=plt.subplots(figsize=(8,4))
    for base in ('dqn','dueling_double'):
        names=[f'{base}_lr0.0001',base,f'{base}_lr0.01']
        if all(n in summary for n in names):
            ax.plot([.0001,.001,.01],[summary[n]['final_median'] for n in names],marker='o',label=base)
    ax.set(xscale='log',xlabel='Learning rate',ylabel='Финальная оценочная награда');ax.legend();ax.grid(alpha=.2)
    save(fig,out,'sensitivity')

if __name__=='__main__':
    main()
