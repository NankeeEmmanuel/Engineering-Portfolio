import numpy as np
import matplotlib.pyplot as plt
from time import perf_counter
from pathlib import Path
import csv
OUT=Path(__file__).resolve().parent
L=.2; alpha=.35/(1100*3000); end=86400
cases=[('A',10,.4),('B',20,.4),('C',40,.4),('D',80,.4),('E',20,.6),('F',20,.1)]
def exact(x,t):
    m=np.arange(1,200,2)[:,None]
    return 4+104/np.pi*np.sum(np.sin(m*np.pi*x/L)/m*np.exp(-alpha*(m*np.pi/L)**2*t),axis=0)
def solve(N,r,t):
    dx=L/N; dt=r*dx**2/alpha
    u=np.full(N+1,30.); u[[0,-1]]=4
    steps=int(np.ceil(t/dt)); start=perf_counter()
    for j in range(steps):
        s=alpha*min(dt,t-j*dt)/dx**2
        u[1:-1]=u[1:-1]+s*(u[2:]-2*u[1:-1]+u[:-2])
    return u,steps,perf_counter()-start
rows=[]
for name,N,r in cases:
    x=np.linspace(0,L,N+1); u,steps,_=solve(N,r,end)
    runtime=np.median([solve(N,r,end)[2] for _ in range(7)])
    error=np.sqrt(np.mean((u-exact(x,end))**2))
    rows.append([name,N,r,steps,u[N//2],error,runtime])
with open(OUT/'results.csv','w') as f:
    w=csv.writer(f);w.writerow(['Case','N','r','Steps','Center_C','RMSE_C','Median_runtime_s']);w.writerows(rows)
print(*rows,sep='\n')
x=np.linspace(0,L,81)
for h in [0,1,4,8,12,24]:
    u=solve(80,.4,h*3600)[0];plt.plot(x*100,u,label=f'{h} h');print('center',h,u[40])
plt.xlabel('Position (cm)');plt.ylabel('Temperature (°C)');plt.legend();plt.grid(alpha=.25);plt.tight_layout();plt.savefig(OUT/'temperature.png',dpi=200);plt.close()
for r in [.4,.6]:
    ts=np.linspace(0,end,121); errors=[np.max(np.abs(solve(20,r,t)[0]-exact(np.linspace(0,L,21),t))) for t in ts[1:]]
    plt.semilogy(ts[1:]/3600,errors,label=f'r = {r}')
plt.xlabel('Cooling time (h)');plt.ylabel('Maximum absolute error (°C)');plt.legend();plt.grid(alpha=.25);plt.tight_layout();plt.savefig(OUT/'stability.png',dpi=200);plt.close()
plt.loglog([a[1] for a in rows[:4]],[a[5] for a in rows[:4]],'o-');plt.xlabel('Spatial intervals');plt.ylabel('RMSE (°C)');plt.grid(alpha=.25);plt.tight_layout();plt.savefig(OUT/'convergence.png',dpi=200);plt.close()
plt.loglog([a[1] for a in rows[:4]],[a[6]*1000 for a in rows[:4]],'o-');plt.xlabel('Spatial intervals');plt.ylabel('Median runtime (ms)');plt.grid(alpha=.25);plt.tight_layout();plt.savefig(OUT/'runtime.png',dpi=200);plt.close()
