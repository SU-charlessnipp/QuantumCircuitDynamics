import numpy as np

def rk4(f, y0, t0, tf, N, normalize=False):
    ts = np.linspace(t0, tf, N)
    dt = (tf - t0) / N
    ys = []
    ys.append(y0)
    for i in range(N-1):
        k1 = f(ts[i], ys[i])
        k2 = f(ts[i] + dt/2, ys[i] + dt*(k1/2))
        k3 = f(ts[i] + dt/2, ys[i] + dt*(k2/2))
        k4 = f(ts[i] + dt, ys[i] + dt*k3)
        ys.append(ys[i] + (dt/6)*(k1 + 2*k2 + 2*k3 + k4))
        if normalize: ys[i+1] /= np.linalg.norm(ys[i+1])
    return {"ts" : ts, "ys" : np.array(ys)}

def forward_euler(f, y0, t0, tf, N, normalize=False):
    ts = np.linspace(t0, tf, N)
    dt = (tf - t0) / N
    ys = np.zeros((N, np.shape(y0)[0]), dtype='complex')
    ys[0] = y0
    for i in range (N-1):
        ys[i+1] = ys[i] + dt*f(ts[i], ys[i])
        if normalize: ys[i+1] /= np.linalg.norm(ys[i+1])
    return {'ts': ts, 'ys': ys}