#!/usr/bin/env python3
# Nanobot KM/KMA/KMAR simulation & animation (interactive with dynamic demand labels)
#
# Enhancements:
# - Right-side parameter panel with ALL parameters + live success S(t)
# - Remaining demand labels above each site (live)
# - M, A, R concentrations at each site listed in the panel (live)
# - Optional radial concentration plot around Site 1 (M static, A/R time-varying)
#
# Usage examples:
#   python nanobot_simulation_dynamic.py --arrangement a --alg KMAR --tmax 2000 --show
#   python nanobot_simulation_dynamic.py --arrangement c --alg KMA  --tmax 3000 --save out.gif
#   python nanobot_simulation_dynamic.py --arrangement a --alg KMAR --tmax 2000 --save out.gif --panel --radial
#
import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.patches import Circle

# -----------------------------
# Parameters (paper-aligned defaults; tweak as desired)
# -----------------------------
alg = "KMA"
arragment = "e"
phi_max = 0.005           # domain size (square) [m]
alpha   = 2e-5            # step size [m/step]
epsilon = 2e-5            # site detection radius [m]
m       = 1e-6            # Gaussian width for M
n       = 55              # number of agents
T_max   = 2000       # default runtime (keep moderate for interactivity)
metric_step = 250         # evaluate metric periodically
b_default   = 6e-11       # orientation-bias
stride_multiplier = 4
K_threshold = 0.002
record_every = 50

# Chemicals
P_A = 10.0
D_A = 1e-9
P_R = 50.0
D_R = 1e-9
r_KM = 1.0                # K-to-M conversion (1 K satisfies 1 unit of demand by default)
r_AM = 1e7


# -----------------------------
# Arrangements (a)-(e)
# -----------------------------
def get_arrangement(which="b"):
    if which == "a":
        c = 2
        P_M = np.array([25., 25.])
        y = np.array([[.0015, .0025], [.0035, .0025]])
    elif which == "b":
        c = 2
        P_M = np.array([15., 35.])
        y = np.array([[.0015, .0025], [.0035, .0025]])
    elif which == "c":
        c = 5
        P_M = np.array([10.,10.,10.,10.,10.])
        y = np.array([[.0025,.0025],[.001,.004],[.001,.001],[.004,.004],[.004,.001]])
    elif which == "d":
        c = 5
        P_M = np.array([10.,10.,10.,10.,10.])
        y = np.array([[.0008,.0027],[.0012,.0023],[.0008,.0023],[.0012,.0027],[.004,.0025]])
    else:   # "e"
        c = 3
        P_M = np.array([46.,2.,2.])
        y = np.array([[.0025,.0025],[.001,.002],[.004,.003]])
    return c, P_M, y

# -----------------------------
# Field helpers
# -----------------------------
def l2_dist(x1, x2):
    return np.linalg.norm(x2 - x1)

def gamma_M(x, P_M, y):
    # γ_M(x) = (1/(π m)) * Σ_j P_Mj * exp(-||x - y_j||^2 / m)
    diffs  = y - x                      # [c, 2]
    r2     = np.sum(diffs**2, axis=1)   # [c]
    return np.sum(P_M * np.exp(-r2 / m)) / (np.pi * m)

def GRAD_gamma_M(x, P_M, y):
    # ∇γ_M(x) = (2/(π m^2)) * Σ_j P_Mj * exp(-||x - y_j||^2 / m) * (y_j - x)
    diffs  = y - x
    r2     = np.sum(diffs**2, axis=1)
    w      = P_M * np.exp(-r2 / m)                  # [c]
    scale  = 2.0 / (np.pi * (m**2))
    return scale * np.sum(w[:, None] * diffs, axis=0)

def gamma_A(x, t, A, y):
    # γ_A(x,t) = (P_A/(4πD_A)) * Σ_j Σ_{t*∈A_j} exp(-||x-y_j||^2 / (4 D_A (t-t*))) / (t-t*)
    total = 0.0
    for j in range(len(y)):
        for tstar in A[j]:
            dt = (t - tstar)
            if dt <= 0:
                continue
            r2 = l2_dist(x, y[j])**2
            total += np.exp(- r2 / (4 * D_A * dt)) / dt
    return (P_A / (4 * np.pi * D_A)) * total

def GRAD_gamma_A(x, t, A, y):
    # ∇γ_A(x,t) = (P_A/(8πD_A^2)) * Σ_j Σ_{t*} exp(-r2/(4D_A dt)) * (y_j - x) / (dt^2)
    total = np.array([0.0, 0.0])
    for j in range(len(y)):
        diff = (y[j] - x)
        r2   = np.dot(diff, diff)
        for tstar in A[j]:
            dt = (t - tstar)
            if dt <= 0:
                continue
            w = np.exp(- r2 / (4 * D_A * dt)) / (dt**2)
            total += w * diff
    return (P_A / (8 * np.pi * (D_A**2))) * total

def gamma_R(x, t, R, y):
    # γ_R(x,t) = (P_R/(4πD_R)) * Σ_j Σ_{t*∈R_j} exp(-||x-y_j||^2 / (4 D_R (t-t*))) / (t-t*)
    total = 0.0
    for j in range(len(y)):
        for tstar in R[j]:
            dt = (t - tstar)
            if dt <= 0:
                continue
            r2 = l2_dist(x, y[j])**2
            total += np.exp(- r2 / (4 * D_R * dt)) / dt
    return (P_R / (4 * np.pi * D_R)) * total

def GRAD_gamma_R(x, t, R, y):
    # ∇γ_R(x,t) = (P_R/(8πD_R^2)) * Σ_j Σ_{t*} exp(-r2/(4D_R dt)) * (y_j - x) / (dt^2)
    total = np.array([0.0, 0.0])
    for j in range(len(y)):
        diff = (y[j] - x)
        r2   = np.dot(diff, diff)
        for tstar in R[j]:
            dt = (t - tstar)
            if dt <= 0:
                continue
            w = np.exp(- r2 / (4 * D_R * dt)) / (dt**2)
            total += w * diff
    return (P_R / (8 * np.pi * (D_R**2))) * total


def metric(K, P_M):
    return np.sum(np.minimum(K / r_KM, P_M)) / np.sum(P_M)

# -----------------------------
# One step of motion (Explore/Follow)
# -----------------------------
def step_pos(x, t, A, R, b, P_M, y, alg):
    trials = 0
    while True:
        if alg == "RW":
            beta = np.random.uniform(-np.pi, np.pi)
            mu = np.array([1.0, 0.0])
        else:
            gM = GRAD_gamma_M(x, P_M, y) if gamma_M(x, P_M, y) != 0 else np.array([0.0, 0.0])
            gA = GRAD_gamma_A(x, t, A, y) if alg in ("KMA", "KMAR") else np.array([0.0, 0.0])
            gR = GRAD_gamma_R(x, t, R, y) if alg == "KMAR" else np.array([0.0, 0.0])
            mu = gM + gA - gR
            if np.allclose(mu, 0.0):
                beta = np.random.uniform(-np.pi, np.pi)
                mu = np.array([1.0, 0.0])
            else:
                var = 1.0 / (b * np.linalg.norm(mu))
                beta = np.random.normal(loc=0.0, scale=np.sqrt(var), size=1)[0]
                beta = (beta + np.pi) % (2*np.pi) - np.pi

        rot = np.array([[np.cos(beta), -np.sin(beta)],
                        [np.sin(beta),  np.cos(beta)]])
        theta = rot @ mu
        if np.linalg.norm(theta) == 0:
            theta = np.array([1.0, 0.0])
        x_new = x + alpha * theta / np.linalg.norm(theta)

        if 0 <= x_new[0] <= phi_max and 0 <= x_new[1] <= phi_max:
            return x_new
        trials += 1
        if trials >= 10:
            return x

# -----------------------------
# Simulator
# -----------------------------
def run_sim(which="a", alg="KMAR", b=b_default, seed=0, tmax=T_max, record_every=25):
    rng = np.random.default_rng(seed)
    c, P_M, y = get_arrangement(which)

    xs = rng.uniform(0, phi_max, size=(n, 2))
    terminated = np.zeros(n, dtype=bool)
    K = np.zeros(c, dtype=int)
    A = [[] for _ in range(c)]
    R = [[] for _ in range(c)]
    metric_hist = [0.0]

    xs_hist = [xs.copy()]
    K_hist  = [K.copy()]

    for t in range(1, tmax+1):
        for i in range(n):
            if terminated[i]:
                continue
            xs[i] = step_pos(xs[i], t, A, R, b, P_M, y, alg)
            for j in range(c):
                if l2_dist(xs[i], y[j]) <= epsilon:
                    K[j] += 1
                    if alg == "KMA":
                        A[j].append(t)
                    elif alg == "KMAR":
                        if (gamma_A(y[j], t, A, y) / P_M[j]) < r_AM:
                            A[j].append(t)
                        else:
                            R[j].append(t)
                    terminated[i] = True
                    break

        if t % metric_step == 0:
            metric_hist.append(metric(K.astype(float), P_M))

        if t % record_every == 0:
            xs_hist.append(xs.copy())
            K_hist.append(K.copy())

    return {
        "xs_hist": xs_hist,
        "K_hist":  K_hist,
        "sites": y,
        "P_M": P_M,
        "K": K,
        "A": A,
        "R": R,
        "metric_hist": metric_hist,
        "arrangement": which,
        "alg": alg,
        "b": b,
        "record_every": record_every
    }

# -----------------------------
# Utilities for panel and profiles
# -----------------------------
def metric_from_K(K, P_M):
    return np.sum(np.minimum(K / r_KM, P_M)) / np.sum(P_M)

def build_param_text(result):
    lines = []
    lines.append("Parameters")
    lines.append("──────────")
    lines.append(f"arrangement: {result['arrangement']}")
    lines.append(f"algorithm:   {result['alg']}")
    lines.append(f"n (bots):    {n}")
    lines.append(f"phi_max:     {phi_max}")
    lines.append(f"alpha:       {alpha}")
    lines.append(f"epsilon:     {epsilon}")
    lines.append(f"m (M width): {m}")
    lines.append(f"b (bias):    {result['b']}")
    lines.append(f"T_max:       {T_max}")
    lines.append(f"record_every:{result['record_every']}")
    lines.append("")
    lines.append("Chemicals")
    lines.append("─────────")
    lines.append(f"P_A: {P_A}   D_A: {D_A}")
    lines.append(f"P_R: {P_R}   D_R: {D_R}")
    lines.append(f"r_KM: {r_KM}  r_AM: {r_AM}")
    lines.append("")
    lines.append("Site demands (P_M)")
    lines.append("──────────────────")
    for j, val in enumerate(result["P_M"]):
        lines.append(f"Site {j+1}: {val}")
    lines.append("")
    lines.append("Concentrations @ sites")
    lines.append("(M, A(t), R(t))")
    lines.append("────────────────")
    # placeholders; will fill per frame
    return "\n".join(lines)

def precompute_M_field(P_M, y, grid_res=80):
    xs = np.linspace(0, phi_max, grid_res)
    ys = np.linspace(0, phi_max, grid_res)
    X, Y = np.meshgrid(xs, ys)
    pts = np.stack([X.ravel(), Y.ravel()], axis=1)
    M_vals = np.array([gamma_M(p, P_M, y) for p in pts]).reshape(X.shape)
    return X, Y, M_vals

def radial_profile(one_site_center, P_M, y, t, A, R, max_r=3*epsilon, n_r=60):
    # Along a ray to the +x direction (simple & lightweight)
    radii = np.linspace(0.0, max_r, n_r)
    pts = np.column_stack([one_site_center[0] + radii, np.full_like(radii, one_site_center[1])])
    Mv = np.array([gamma_M(p, P_M, y) for p in pts])
    Av = np.array([gamma_A(p, t, A, y) for p in pts])
    Rv = np.array([gamma_R(p, t, R, y) for p in pts])
    return radii, Mv, Av, Rv

# -----------------------------
# Interactive animation (unchanged main view)
# -----------------------------
def show_animation(result):
    xs_hist = result["xs_hist"]
    K_hist  = result["K_hist"]
    sites   = result["sites"]
    P_M     = result["P_M"]

    fig, ax = plt.subplots(figsize=(6,6), dpi=120)
    ax.set_xlim(0, phi_max)
    ax.set_ylim(0, phi_max)
    ax.set_aspect('equal', adjustable='box')
    ax.set_title(f"Nanobot simulation – {result['alg']} – arrangement {result['arrangement']}")

    for j in range(sites.shape[0]):
        ax.add_patch(Circle(sites[j], epsilon, fill=False, lw=1.2, ec='gray', zorder=1))
    ax.scatter(sites[:,0], sites[:,1], marker='x', s=60, c='black', zorder=2)

    labels = []
    for j, (xj, yj) in enumerate(sites):
        remaining0 = max(P_M[j] - K_hist[0][j] / r_KM, 0.0)
        txt = ax.text(xj, yj + epsilon * 1.5,
                      f"{remaining0:.0f}",
                      ha='center', va='bottom', fontsize=10, fontweight='bold',
                      color='blue', zorder=5)
        labels.append(txt)

    bots_scatter = ax.scatter(xs_hist[0][:,0], xs_hist[0][:,1],
                              s=30, c='tab:red', edgecolor='k', linewidths=0.5, zorder=3)

    def init():
        bots_scatter.set_offsets(xs_hist[0])
        return (bots_scatter, *labels)

    def animate(ii):
        bots_scatter.set_offsets(xs_hist[ii])
        Kj = K_hist[ii]
        for j, txt in enumerate(labels):
            remaining = max(P_M[j] - Kj[j] / r_KM, 0.0)
            txt.set_text(f"{remaining:.0f}")
        return (bots_scatter, *labels)

    global _anim_ref
    _anim_ref = animation.FuncAnimation(fig, animate, init_func=init,
                                        frames=len(xs_hist), interval=80, blit=False)
    plt.tight_layout()
    plt.show()

# -----------------------------
# Save animation with right-side panel (+ optional radial plot)
# -----------------------------
def show_animation_with_panel(
        result,
        interval=200,
        out_path="nanobot_simulation_with_halos.gif",
        fps=6,
        K_threshold=0.002,     # threshold for T_fin
        tfin_check_stride=stride_multiplier,
        tfin_smooth_window=5,
        S_current = 0
):
    """Interactive animation with RGB halos, dynamic T_fin display in panel (not title),
    and taller figure to fit all parameters comfortably."""
    xs_hist = result["xs_hist"]
    K_hist  = result["K_hist"]
    sites   = result["sites"]
    P_M     = result["P_M"]
    A       = result["A"]
    R       = result["R"]

    import matplotlib.pyplot as plt
    from matplotlib import animation
    from matplotlib.patches import Circle
    import numpy as np

    # ---------------- Visual halo parameters ----------------
    HALO_GRID_RES = 100
    HALO_SIGMA    = 6 * epsilon
    HALO_ALPHA    = 0.65

    # ------------- Helpers -------------
    def metric_from_K(K, P_M):
        return np.sum(np.minimum(K / r_KM, P_M)) / np.sum(P_M)

    def build_param_text_full():
        lines = []
        lines.append("Parameters")
        lines.append("──────────")
        lines.append(f"arrangement: {result['arrangement']}")
        lines.append(f"algorithm:   {result['alg']}")
        lines.append(f"n (bots):    {n}")
        lines.append(f"phi_max:     {phi_max}")
        lines.append(f"alpha:       {alpha}")
        lines.append(f"epsilon:     {epsilon}")
        lines.append(f"m (M width): {m}")
        lines.append(f"b (bias):    {result['b']}")
        lines.append(f"T_max:       {T_max}")
        lines.append(f"record_every:{result['record_every']}")
        lines.append("")
        lines.append("Chemicals")
        lines.append("─────────")
        lines.append(f"P_A: {P_A}   D_A: {D_A}")
        lines.append(f"P_R: {P_R}   D_R: {D_R}")
        lines.append(f"r_KM: {r_KM}  r_AM: {r_AM}")
        lines.append("")
        lines.append("Site demands (P_M)")
        lines.append("──────────────────")
        for j, val in enumerate(P_M):
            lines.append(f"Site {j+1}: {val}")
        lines.append("")
        lines.append("Concentrations @ sites")
        lines.append("(M, A(t), R(t))")
        lines.append("────────────────")
        return "\n".join(lines)

    # ---- Dynamic T_fin state ----
    S_seq = []
    dS_seq = []
    tfin_found = False
    T_fin_val = None

    def causal_avg(seq, window):
        if window <= 1 or len(seq) == 0:
            return seq[-1] if len(seq) else 0.0
        w = min(window, len(seq))
        return float(np.mean(seq[-w:]))

    def panel_text_with_concs(ii, Savg_prime_val, Tfin_str_now):
        t_real = ii * result["record_every"]
        lines = build_param_text_full().splitlines()
        for j in range(len(sites)):
            Mj = gamma_M(sites[j], P_M, sites)
            Aj = gamma_A(sites[j], t_real, A, sites)
            Rj = gamma_R(sites[j], t_real, R, sites)
            lines.append(f"S{j+1}: M={Mj:.2e}  A={Aj:.2e}  R={Rj:.2e}")
        lines.append("")
        S_now = S_seq[-1] if S_seq else metric_from_K(K_hist[ii].astype(float), P_M)
        lines.append(f"t: {t_real}")
        lines.append(f"S(t): {S_now:.3f}")
        lines.append(f"(K={K_threshold:.4f})")
        lines.append(f"T_fin: {Tfin_str_now}")
        return "\n".join(lines)

    # ---------------- Figure layout ----------------
    fig = plt.figure(figsize=(10.0, 7.5), dpi=120)  # ⬅️ Taller (was 5.4 before)
    gs = fig.add_gridspec(1, 2, width_ratios=[3.0, 2.0], wspace=0.30)
    ax = fig.add_subplot(gs[0,0])
    ax_txt = fig.add_subplot(gs[0,1]); ax_txt.axis("off")

    ax.set_xlim(0, phi_max)
    ax.set_ylim(0, phi_max)
    ax.set_aspect('equal')
    ax.set_title(f"Nanobot simulation – {result['alg']} – arrangement {result['arrangement']}")

    # ---------------- Build per-pixel distances ----------------
    xs = np.linspace(0, phi_max, HALO_GRID_RES)
    ys = np.linspace(0, phi_max, HALO_GRID_RES)
    X, Y = np.meshgrid(xs, ys)
    dist2_list = np.array([(X - s[0])**2 + (Y - s[1])**2 for s in sites])

    # ---------------- Halo image ----------------
    halo_img = np.zeros((HALO_GRID_RES, HALO_GRID_RES, 3), dtype=float)
    halo_im = ax.imshow(halo_img, origin='lower',
                        extent=[0, phi_max, 0, phi_max],
                        interpolation='bilinear', alpha=HALO_ALPHA, zorder=0)

    # ---------------- Sites + labels ----------------
    for j in range(sites.shape[0]):
        ax.add_patch(Circle(sites[j], epsilon, fill=False, lw=1.0, ec='dimgray', zorder=1))
    ax.scatter(sites[:,0], sites[:,1], marker='x', c='black', s=40, zorder=2)

    labels = []
    for j, (xj, yj) in enumerate(sites):
        remaining0 = max(P_M[j] - K_hist[0][j] / r_KM, 0.0)
        txt = ax.text(xj, yj + epsilon * 1.5, f"{remaining0:.0f}",
                      ha='center', va='bottom', fontsize=9, color='blue', fontweight='bold', zorder=4)
        labels.append(txt)

    # ---------------- Bots ----------------
    bots_scatter = ax.scatter(xs_hist[0][:,0], xs_hist[0][:,1],
                              s=10, c='tab:red', edgecolor='k', linewidths=0.3, zorder=5)

    # ---------------- Panel ----------------
    S0 = metric_from_K(K_hist[0].astype(float), P_M)
    S_seq.append(S0)
    dS_seq.append(0.0)
    Savg_prime0 = causal_avg(dS_seq, tfin_smooth_window)
    txt_obj = ax_txt.text(0.0, 1.0, panel_text_with_concs(0, Savg_prime0, "—"),
                          ha='left', va='top', family='monospace', fontsize=9)

    # ---------------- Halo builder ----------------
    def build_halo_rgb_for_frame(ii):
        t_real = ii * result["record_every"]
        M_amps = np.array([gamma_M(sites[j], P_M, sites) for j in range(len(sites))])
        A_amps = np.array([gamma_A(sites[j], t_real, A, sites) for j in range(len(sites))])
        R_amps = np.array([gamma_R(sites[j], t_real, R, sites) for j in range(len(sites))])

        def norm_amps(v):
            vmax = np.percentile(v, 95.0)
            if vmax <= 0: vmax = 1e-12
            return np.clip(v / vmax, 0.0, 1.0)

        Mw, Aw, Rw = map(norm_amps, [M_amps, A_amps, R_amps])
        denom = 2.0 * (HALO_SIGMA**2)
        Rch = np.zeros_like(X); Gch = np.zeros_like(X); Bch = np.zeros_like(X)
        for j in range(len(sites)):
            g = np.exp(-dist2_list[j] / denom)
            Rch += Mw[j] * g
            Gch += Aw[j] * g
            Bch += Rw[j] * g
        return np.stack([np.clip(Rch, 0, 1),
                         np.clip(Gch, 0, 1),
                         np.clip(Bch, 0, 1)], axis=-1)

    # ---------------- Animation funcs ----------------
    def init():
        bots_scatter.set_offsets(xs_hist[0])
        halo_im.set_data(build_halo_rgb_for_frame(0))
        return bots_scatter, txt_obj, halo_im, *labels

    def animate(ii):
        nonlocal tfin_found, T_fin_val, S_current
        bots_scatter.set_offsets(xs_hist[ii])
        Kj = K_hist[ii]
        for j, txt in enumerate(labels):
            remaining = max(P_M[j] - Kj[j] / r_KM, 0.0)
            txt.set_text(f"{remaining:.0f}")

        # Update S(t)
        S_now = metric_from_K(K_hist[ii].astype(float), P_M)
        if ii >= len(S_seq):
            S_prev = S_seq[-1]
            dS_seq.append(max(S_now - S_prev, 0.0))
            S_seq.append(S_now)

        Savg_prime_now = causal_avg(dS_seq, tfin_smooth_window)
        if (not tfin_found) and (ii % tfin_check_stride == 0) and (ii > 0):
            S_thresh = S_now - S_current
            S_current = S_now
            print(S_thresh)
            if S_thresh <= K_threshold:
                tfin_found = True
                T_fin_val = ii * result["record_every"]


        Tfin_str_now = f"{T_fin_val}" if tfin_found else "—"

        txt_obj.set_text(panel_text_with_concs(ii, Savg_prime_now, Tfin_str_now))
        halo_im.set_data(build_halo_rgb_for_frame(ii))
        return bots_scatter, txt_obj, halo_im, *labels

    anim = animation.FuncAnimation(fig, animate, init_func=init,
                                   frames=len(xs_hist), interval=interval, blit=False)

    # ---- Save GIF ----
    print(f"Saving animation to {out_path} ...")
    anim.save(out_path, writer="pillow", fps=fps)
    print("✅ GIF saved successfully!")

    plt.show()




# -----------------------------
# CLI
# -----------------------------
def main():
    parser = argparse.ArgumentParser(description="Nanobot simulation with dynamic demand labels & optional panel")
    parser.add_argument("--arrangement", choices=list("abcde"), default=arragment)
    parser.add_argument("--alg", choices=["RW","KM","KMA","KMAR"], default=alg)
    parser.add_argument("--tmax", type=int, default=T_max)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--b", type=float, default=b_default)
    parser.add_argument("--record-every", type=int, default=record_every)

    # UI/Output options
    parser.add_argument("--show", action="store_true", help="open interactive Matplotlib window")
    parser.add_argument("--save", type=str, default="", help="path to save a GIF (e.g., out.gif)")
    parser.add_argument("--panel", action="store_true", help="use the right-side parameter panel view for GIF")
    parser.add_argument("--radial", action="store_true", help="(panel mode) include radial concentration plot")
    parser.add_argument("--interval", type=int, default=200, help="ms between frames (slower if larger)")
    parser.add_argument("--fps", type=int, default=8, help="GIF frames per second")
    args = parser.parse_args()

    result = run_sim(which=args.arrangement, alg=args.alg, b=args.b,
                     seed=args.seed, tmax=args.tmax, record_every=args.record_every)


    show_animation_with_panel(result, interval=args.interval)



if __name__ == "__main__":
    main()
