import jax, jax.numpy as jnp, numpy as np, time, sys, os
try:
    from .naca_data import batch, H, W
except ImportError:
    from naca_data import batch, H, W
C = [12, 24, 48, 48]
def init(key):
    ks = jax.random.split(key, 6); P = {}; ci = 1
    for i, co in enumerate(C):
        P[f'c{i}w'] = jax.random.normal(ks[i], (3, 3, ci, co)) * np.sqrt(2/(9*ci)); P[f'c{i}b'] = jnp.zeros(co); ci = co
    f = C[-1] * (H//8) * (W//8)
    P['d0w'] = jax.random.normal(ks[4], (f, 128)) * np.sqrt(2/f); P['d0b'] = jnp.zeros(128)
    P['d1w'] = jax.random.normal(ks[5], (128, 3)) * .05; P['d1b'] = jnp.zeros(3); return P
def fwd(P, x):
    for i in range(4):
        x = jax.lax.conv_general_dilated(x, P[f'c{i}w'], (1, 1), 'SAME', dimension_numbers=('NHWC', 'HWIO', 'NHWC')) + P[f'c{i}b']
        x = jax.nn.relu(x)
        if i < 3: x = jax.lax.reduce_window(x, -jnp.inf, jax.lax.max, (1, 2, 2, 1), (1, 2, 2, 1), 'VALID')
    x = x.reshape(x.shape[0], -1)
    return jax.nn.relu(x @ P['d0w'] + P['d0b']) @ P['d1w'] + P['d1b']
def loss(P, x, y, w): return jnp.sum(w * (fwd(P, x) - y) ** 2) / jnp.sum(w)
@jax.jit
def step(P, S, x, y, w, lr, k):
    l, g = jax.value_and_grad(loss)(P, x, y, w)
    S = {n: (.9*S[n][0] + .1*g[n], .999*S[n][1] + .001*g[n]**2) for n in P}
    P = {n: P[n] - lr * (S[n][0]/(1 - .9**k)) / (jnp.sqrt(S[n][1]/(1 - .999**k)) + 1e-8) for n in P}
    return P, S, l
if __name__ == '__main__':
    steps_total, budget = int(sys.argv[1]), float(sys.argv[2]); rng = np.random.default_rng(int(time.time()))
    if os.path.exists('state.npz'):
        z = np.load('state.npz', allow_pickle=True); P = {k: jnp.array(v) for k, v in z['P'].item().items()}
        S = {k: (jnp.array(a), jnp.array(b)) for k, (a, b) in z['S'].item().items()}; k0 = int(z['k'])
    else:
        P = init(jax.random.PRNGKey(0)); S = {n: (jnp.zeros_like(v), jnp.zeros_like(v)) for n, v in P.items()}; k0 = 0
    t0 = time.time(); ema = None; k = k0
    while k < steps_total and time.time() - t0 < budget:
        k += 1; lr = 2e-3 * (.5 * (1 + np.cos(np.pi * min(k / steps_total, 1)))) + 2e-5
        x, y, w = batch(rng, 64); P, S, l = step(P, S, x, y, w, lr, float(k)); ema = float(l) if ema is None else .98*ema + .02*float(l)
        if k % 100 == 0: print(k, round(ema, 4), round(time.time() - t0), 's', flush=True)
    np.savez('state.npz', P={n: np.array(v) for n, v in P.items()}, S={n: (np.array(a), np.array(b)) for n, (a, b) in S.items()}, k=k)
    np.savez_compressed('naca_net_weights.npz', **{n: np.array(v, dtype=np.float32) for n, v in P.items()})  # what the app loads
    print('saved at step', k)
