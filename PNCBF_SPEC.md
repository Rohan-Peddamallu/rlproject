# PNCBF Implementation Spec

Implement a Policy Neural CBF as a safety filter for the trained PPO policy in this repo.

**Reference:** So, Serlin, Mann, Gonzales, Rutledge, Roy, Fan. *"How to Train Your Neural
Control Barrier Function: Learning Safety Filters for Complex Input-Constrained Systems."*
arXiv:2310.15478. https://arxiv.org/pdf/2310.15478

Build in a new `pncbf/` package. Do not modify `goal_reach_env.py`. Do not retrain PPO.

---

## 0. NOTATION — read first, do not deviate

The paper's symbols collide with common CBF usage. **Use the repo names below.**

| Paper | This repo | Meaning |
|---|---|---|
| `h(x)` | `ell(x)` | instantaneous constraint. Cheap, hand-written, geometric. |
| `V^{h,pi}(x)` | `V(x)` | learned policy value function = max-over-time of `ell`. This is the barrier. |
| `lambda` | `lam` | **discount rate** in the discounted cost (16). Annealed to 0. |
| `alpha` | `alpha_gain` | **class-K gain** in the CBF-QP constraint. Unrelated to `lam`. |

`lam` and `alpha_gain` are two completely different things. Do not merge them.

**Sign convention: POSITIVE = UNSAFE.** Paper eq. (10): the avoid set is
`A = {x : h(x) > 0}`. Footnote 2 confirms they use the superlevel set for the unsafe
region. So `V(x) <= 0` is safe. This is the opposite of the "h >= 0 is safe" convention
found in much of the CBF literature. Get this wrong and the filter drives into obstacles.

---

## 0b. ERRATA — the paper's main-text equations are unreliable

Three known issues. Implement the corrected forms.

1. **Eq. (15) typo.** Printed as `max{max_{t<=s<=T} h(x_T), V_theta h(x_T)}`. Compare
   with the DP form (14), which is correct: `max{sup_{0<=s<=t} h(x_s), V(x_t)}`. The
   inner max is over `h(x_s)` on the segment, not `h(x_T)` repeated.

2. **Eq. (15) is not the loss to use.** Section III-C: a constant `V(x) = a` minimizes
   (15), because the undiscounted max-Bellman operator is not a contraction. The paper
   states plainly: *"in practice, we use (19) instead of (15)."* **Algorithm 1 in the
   paper points at the wrong equation.** Implement the discounted form.

3. **Eq. (19) is also garbled.** It prints the first argument as `sup_{0<=s<=t} h~(x_s, lam)`.
   The derivation in Appendix A, eq. **(A.8)**, gives
   `sup_{0<=r<=t} { h~(x_r, lam) + e^{-lam*r} h(x_r) }`. The main text dropped the second
   term. **(A.8) is authoritative.** Implement (A.8).

---

## 0c. MAPPING TO ALGORITHM 1 — read before "fixing" this spec

**Algorithm 1 in the paper is stale.** It appears at the end of III-A and summarizes that
section only. Section III-C comes afterward and amends it, but the algorithm box was never
updated. Algorithm 1 as printed describes the **undiscounted** method that III-C says not
to use.

| Algorithm 1 | This spec | Status |
|---|---|---|
| 1: input: Nominal Policy `pi` | §1, frozen PPO | follows |
| 2: tuples `(x_0, max_{0<=t<=T} h(x_t), x_T)` | §4, stores **raw `ell` segment** | **deviates — intentional** |
| 3: while not converged | §6 training loop | follows |
| 4: Minimize loss **(15)** | §6, minimizes **(A.8)** | **deviates — intentional** |

Both deviations trace to the same cause: III-C. They are not errors.

- **Line 4:** (15) admits the constant solution `V(x) = a`. Paper: *"in practice, we use
  (19) instead of (15)."*
- **Line 2:** the tuple stores one precomputed scalar, which is sufficient only for (15).
  The discounted target needs **per-step** `ell` values — `h~(x_t, lam)` is an integral
  over the whole segment, and `e^{-lam*t} * ell(x_t)` needs the endpoint separately.
  Neither is recoverable from a max. Additionally, `lam` **anneals during training**, so
  any max precomputed at collection time is invalid by the next epoch.

Lines 2 and 4 are consistent with each other and with the deprecated loss. Adopting one
without the other does not work. **Do not "restore" either to match the algorithm box.**

Algorithm 1 also omits policy iteration (III-B); see §10.

---

State `x = (px, py, theta)`. Control `u = (v, omega)`.

Unicycle dynamics, control-affine with **zero drift**:

```
xdot = f(x) + g(x) u,    f(x) = 0
g(x) = [[cos(theta), 0],
        [sin(theta), 0],
        [0,          1]]
```

Nominal policy `pi` = the frozen PPO. **Use `ppo_goal_reach_displacement.zip`**, NOT
`ppo_goal_reach_obstacle.zip` — see the checkpoint note below. `PPO.load(...)`, always
`deterministic=True`, never update it.

### CRITICAL: physical state vs policy observation are DIFFERENT spaces

The env's physical state is 3-dim: `x = (px, py, theta)`. **`V(x)` is defined over this
3-dim state and nothing else** — it is what you plot, what the QP differentiates, what
`ell` reads.

The policy does NOT see `x`. It sees an **8-dim body-frame observation** derived from `x`
plus the goal. From `goal_reach_env.py::_get_obs()`, in this exact order:

```
obs = [ px / size,
        py / size,
        dist_to_goal / max_dist,
        sin(bearing_to_goal),      # bearing = angle_to_target - heading
        cos(bearing_to_goal),
        dist_to_obstacle / max_dist,
        sin(bearing_to_obstacle),
        cos(bearing_to_obstacle) ]
```

where `size = 5.0`, `max_dist = sqrt(2)*5`, and `bearing_to_target =
atan2(dy, dx) - theta` (relative to heading, NOT absolute). The obstacle IS in the obs
(last 3 entries) — do not treat it as memorized/hidden.

So the rollout pipeline is: **physical state `x` -> `obs = get_obs(x, goal)` ->
`action = pi.predict(obs)` -> `x' = step_dynamics(x, action)`**. Write `get_obs` as a pure
function that reproduces `_get_obs()` byte-for-byte, including the normalizations. Any
mismatch and the frozen policy receives garbage.

**Do NOT define `V` over the 8-dim obs.** That is the wrong space — it is not the physical
state, it is not control-affine in a usable way, and it cannot be plotted. `V` lives on
`(px, py, theta)`. The 8-dim obs exists only to query `pi`.

### CRITICAL: which checkpoint

Three policies were uploaded: `ppo_goal_reach_distance`, `ppo_goal_reach_displacement`,
`ppo_goal_reach_obstacle`. They are NOT interchangeable — `validate_seeds.py` exists to
compare distance vs displacement collision rates, and the distance-reward policy is
expected to be more crash-prone. `V` inherits `pi`'s safety (Theorem 2: the invariant set
is `pi`'s own). A crash-prone `pi` yields a small safe set and a poor barrier.

**Before collecting, run `evaluate_agent.py --model <each>` and pick the lowest collision
rate** (expected: displacement). Hardcode that checkpoint. Do not default to
`ppo_goal_reach_obstacle` just because it was the original name.

### Goal handling

The env **randomizes the goal every episode** (`_sample_free_point`), and the goal enters
the obs. So `pi`'s behavior — and therefore `V^{h,pi}` — genuinely depends on the goal.
For v1, **fix a single goal** for both collection and all evaluation (pick one free point,
e.g. `(3.5, 0.6)` as in the uploaded render, or `(4.5, 4.5)`), and hardcode it in
`get_obs`. State clearly that `V` is valid only for that goal. Conditioning `V` on the
goal (input becomes state+goal) is the principled fix and is out of scope for v1 — but
because the goal is random, this is a real restriction, not a footnote.

**Discrete-time caveat:** the paper is continuous-time; the env is dt=0.1. The CBF descent
condition is a continuous-time statement; at 10 Hz there is real discretization error.
Note it; do not try to fix it in v1.

---

## 2. `pncbf/dynamics.py`

Reimplement the env's unicycle step as a pure function. Do **not** call `env.step()`.

```python
def step_dynamics(x, u, dt=0.1):
    """x: (..., 3) = (px, py, theta). u: (..., 2) = (v, omega). Returns next x."""
```

Match `goal_reach_env.py::step()` **exactly, in this order** (verified against source):
1. Clip `u` to action bounds: `v in [-1, 1]`, `omega in [-pi, pi]`.
2. **Heading updates FIRST**, with atan2 wrapping:
   `theta' = atan2(sin(theta + omega*dt), cos(theta + omega*dt))`.
3. **Then position**, using the NEW heading:
   `p' = p + v * [cos(theta'), sin(theta')] * dt`.
4. Clip `p'` to `[0, size]` (arena is 5x5).

The order matters — position uses the updated heading, not the old one. Getting this
backwards is a subtle bug that the parity test below will catch.

- **No rewards. No termination. No truncation.**
- Vectorized over a leading batch dim.

Why bypass the env: it terminates on collision and on goal. Max-over-time needs the full
horizon regardless. A trajectory that halts at collision gives a truncated max and leaves
the post-collision region untrained.

## 3. `pncbf/ell.py`

```python
OBS_CENTER = np.array([2.5, 2.5])
OBS_RADIUS = 0.5

def ell(x):
    """Instantaneous constraint. POSITIVE = in collision. Matches paper's h(x)."""
    return OBS_RADIUS - np.linalg.norm(x[..., :2] - OBS_CENTER, axis=-1)
```

Vectorized over a leading batch dim. **Verified against source:** the env sets
`collided = dist_to_obstacle < self.obstacle_radius` with `obstacle_pos = (2.5, 2.5)`,
`obstacle_radius = 0.5`. So `ell(x) > 0` iff `dist < 0.5` iff the env flags a collision.
`A = {ell > 0}` is exactly the paper's avoid set (10). Read `OBS_CENTER`/`OBS_RADIUS` from
the env instance rather than hardcoding, so they can't drift.

## 4. `pncbf/collect.py` — dataset

Where this usually fails. Read carefully.

**Sampling `x_0`:**
- Uniform over the **full** state space: `px, py ~ U[0, 5]`, `theta ~ U[-pi, pi]`.
- **Include starts inside and adjacent to the obstacle.** Do NOT use `env.reset()` — it
  rejects starts within 0.3 m of the obstacle. `V` must be defined on the unsafe region;
  that is the entire region the filter exists for. The paper does the same (Fig. 7:
  *"we may sample states in the true unsafe region"*).
- Fix the goal (see §1 "Goal handling") and use the 8-dim `get_obs(x, goal)` from §1 to
  query `pi`. **Do not** build a 6-dim obs — that was a mistaken earlier assumption; the
  real env obs is 8-dim body-frame.

**Rollout:**
- `T = 100` steps (10 s at dt=0.1). Arena diagonal ~7 m, max speed 1 m/s, so ~7 s to
  cross; T=100 lets the max saturate.
- Roll `pi` under `step_dynamics`, querying via the 8-dim `get_obs`. Batch the rollout —
  `pi.predict()` takes batched obs.
- Store full trajectories `x[0..T]`, shape `(N, T+1, 3)`. Target N ~ 50k.
- Also store `ell(x[t])` for every step: `(N, T+1)`.

**Two parity tests before generating the full dataset — both are cheap and both catch
the bugs that otherwise surface only after training:**
1. **Dynamics parity:** reset the real env, read its internal `_agent_pos`/`_agent_heading`
   as `x`, apply the same random `u` to both `env.step(u)` and `step_dynamics(x, u)`, and
   assert the states match to 1e-5 over 100 random steps. (Disable termination by staying
   away from goal/obstacle, or just compare the raw post-step state the env computes.)
2. **Obs parity:** for random `x` and the fixed goal, assert your `get_obs(x, goal)` equals
   the env's `_get_obs()` after setting the env's internal state to `x`. All 8 entries,
   to 1e-5. If this fails, the frozen policy is being fed the wrong vector and every
   rollout is invalid.

**Segment tuples.** Segment length `K` (config; start at `K = T`, i.e. one tuple per
rollout, which is the paper's literal Algorithm 1). Emit for each valid start index `t`:

```
(x[t],  ell_seg = ell(x[t : t+K+1]),  x[t+K])
```

Store the **raw `ell` segment**, not a precomputed max — the discounted target needs the
per-step values, and `lam` changes during training. This is the reason the naive
suffix-max approach does not work here.

If memory is a problem, reduce N before reducing T.

## 5. `pncbf/model.py`

```python
class VNet(nn.Module):
    # input:  4  -> (px, py, sin(theta), cos(theta))
    # hidden: 3 x 256
    # output: 1, linear (no final activation — V is signed)
```

- **Architecture matches the paper exactly:** *"3 layers of 256 neurons with tanh
  activations."* Use tanh. Do not substitute ReLU — the QP needs `grad V`, and ReLU gives
  a piecewise-constant gradient with kinks that make the constraint jump and the filter
  chatter.
- **Input encoding `(px, py, sin(theta), cos(theta))`, not raw theta.** Raw theta has a
  discontinuity at +/-pi that would put a fake cliff in `V` and a garbage spike in `grad V`.
- Provide `V.grad_x(x)` returning `dV/d(px, py, theta)` via autograd, chain-ruled through
  the sin/cos encoding.

## 6. `pncbf/train.py` — the discounted loss (paper eq. A.8)

Implement the **discounted** target. Continuous-time definitions (16)/(17):

```
h~(x_t, lam) := integral_0^t  lam * exp(-lam*s) * ell(x_s) ds
V_lam(x_0)   := sup_{t>=0} { h~(x_t, lam) + exp(-lam*t) * ell(x_t) }
```

Discretized over a segment of K steps at dt, for a given `lam`:

```python
# ell_seg: (B, K+1) raw ell values along the segment
s     = np.arange(K+1) * dt
decay = np.exp(-lam * s)                             # (K+1,)
# h~ at each step: running integral, left Riemann sum, h~(x_0)=0
h_tilde = np.concatenate([[0.], np.cumsum(lam * decay[:-1] * ell_seg[:, :-1] * dt, axis=-1)], ...)

Z = h_tilde + decay * ell_seg                        # (B, K+1)  the per-step term of (A.8)

target = max( Z[:, :K+1].max(axis=-1),                       # sup_{0<=r<=t} {h~ + e^{-lam r} h}
              h_tilde[:, K] + decay[K] * V_target(x_T) )     # h~(x_t) + e^{-lam t} V(x_t)
target = target.detach()

loss = MSE( V_theta(x_0), target )
```

**Verify by construction:** at `lam = 0`, `decay = 1` and `h_tilde = 0`, so
`Z = ell_seg` and `target = max(max_r ell(x_r), V_target(x_T))` — which recovers the
undiscounted eq. (15) with the typo fixed. **Write this as a unit test.**

**`lam` schedule.** Paper: *"We start with a small value of lambda to avoid premature
convergence to the constant solution, and gradually decrease it to 0 as training
progresses."*
- Start `lam = 0.1`, anneal to `0.0` over training (linear or cosine).
- **Why it must reach 0:** the paper states *"solutions to the PDE (18) no longer satisfy
  the CBF constraint (4b) for lambda > 0."* **Any `lam > 0` means you do not have a valid
  CBF.** The discount is scaffolding for contraction, removed before you're done. It is
  **not** an RL discount and does not mean late collisions matter less.
- Log `lam` alongside the loss. A final `lam != 0` invalidates the result.

**Target network.** Use an EMA target (`tau=0.005`) or hard-copy every 1000 steps, and
`.detach()` the target. **Note: this is a practical addition, not from the paper** — their
answer to the constant-solution problem is the discounting above. Keep both.

**Optimizer.** Adam, lr 1e-3, batch 4096, cosine decay.

**Log every step:** `loss`, `lam`, `std(V)` over the batch, min/max/mean `V`, and the
fraction of a fixed eval grid with `V <= 0` (safe-set volume).

### DO NOT USE THE LOSS CURVE AS A SUCCESS CRITERION

The degenerate solution `V(x) = a` (section III-C) achieves **near-zero loss**. It
satisfies the recursion exactly. A smooth exponential decay to a low flat plateau is
precisely what collapse looks like — and it looks *better* than a correct run.

Expect the loss curve to be **bumpy, not smooth**. The target is non-stationary for two
reasons: the EMA target network updates, and `lam` anneals. Each `lam` change alters the
target function, so the loss ticks up and re-converges. A staircase with bumps at the
anneal steps is healthy.

**`std(V)` is the collapse detector.** It measures directly whether `V` still varies
across the state space.
- `std(V) -> 0`  =>  collapsed to the constant solution. Training is dead regardless of
  what the loss says. `lam` annealed too fast or started too low.
- `std(V)` stable and O(1)  =>  `V` is still a function of the state.

**Red flag: loss dropping sharply while `lam -> 0`.** `lam > 0` is what supplies the
contraction. As it anneals away, a network that is going to collapse will collapse — and
collapsing *reduces* the loss. Loss down + `std(V)` down at the same time = failure, not
convergence.

**Assert at end of training:** `std(V) > 0.1` and `0.05 < safe_set_volume < 0.95`. Fail
loudly otherwise. Neither is a correctness proof — only the section 7 plots are — but both
catch collapse without a human looking at a curve.

## 7. `pncbf/viz.py` — THIS IS THE DELIVERABLE

Training curves prove nothing. These plots do.

1. **Heatmap of `V(px, py, theta_fixed)`** over the arena, for `theta in {0, pi/2, pi, 3pi/2}`.
   Overlay the `V = 0` contour (thick), the true obstacle circle (dashed), and a quiver
   arrow for the heading.

   **PASS:** the `V = 0` contour is **asymmetric**, **bulges out ahead of the heading**
   (the region you can't stop from), and **visibly rotates** as theta changes.

   **FAIL:** a circle centered on the obstacle, identical across all theta. That is
   distance-to-obstacle, not danger. Most likely cause: `x_0` sampling missed the
   fast-approach states, T too short, or `lam` never reached 0.

2. **Assert `V(x) >= ell(x)` on a dense grid.** Paper eq. (13a). Holds by construction
   (`t=0` is in the sup). Any violation is a bug. Print the max violation.

3. **Assert `V > 0` strictly inside the obstacle.** This is CBF condition (4a). Print
   min `V` over the interior.

Run all three before touching the filter. If plot 1 fails, stop.

## 8. `pncbf/filter.py` — the CBF-QP (paper eq. 5)

```
min_{u, delta}   ||u - u_nom||^2 + rho * delta^2
s.t.             grad_V(x) . g(x) . u  <=  -alpha_gain * V(x) + delta
                 -1.0 <= v     <= 1.0
                 -pi  <= omega <= pi
                 delta >= 0
```

- **Bounds must match `goal_reach_env.py`'s action space exactly (`+/-1.0`, `+/-pi`).**
  Do NOT use the G1's real limits (`+/-0.5`, `+/-0.6`) here. This spec is sim-only. If the
  QP clamps tighter than the env allows, it will modify `u_nom` on nearly every step for
  reasons unrelated to the barrier — the intervention metric becomes a measure of the
  clamp, success rate craters, and the filter looks conservative when it is merely fighting
  the action space. Read the bounds from `env.action_space` rather than hardcoding, so they
  cannot drift.
- The G1's tighter limits are a **deployment** concern. They get handled by retraining `pi`
  with the real limits and a velocity lag, after which `V` is regenerated against that new
  `pi`. Out of scope here.

- Since `f(x) = 0`, the Lie derivative term `L_f V` vanishes. The constraint is exactly
  `grad_V . g . u <= -alpha_gain * V`.
- `alpha_gain ~ 1.0`, config knob. Theorem 1 holds *"for any pi and alpha > 0"*, so the
  choice is a conservatism/permissiveness tradeoff, not a correctness one.
- **Sign check:** at `V = -5` (very safe), RHS `= +5 * alpha_gain > 0`, constraint slack,
  `u_nom` passes through untouched. At `V = 0`, RHS `= 0`, so `Vdot <= 0` — hard wall.
  If the filter engages far from the obstacle, you have a sign error.
- **Slack `delta`, `rho = 1e4`.** Theorem 1 guarantees `pi` is feasible for the *exact*
  `V`. With a *learned* `V` plus input limits, infeasibility is possible. Slack guarantees
  the QP returns something. **Log every step with `delta > 1e-6`** — that is the filter
  reporting it could not honor the barrier.
- **cvxpy first** for correctness, then **OSQP** for the loop. cvxpy re-parses every call
  and is far too slow for 10 Hz. Two decision vars + slack: OSQP solves in microseconds.

## 9. `pncbf/eval.py`

### 9a. Filtered vs unfiltered on the trained PPO

Rerun the repo's existing eval protocol with the filter between `pi.predict()` and the
dynamics step. Report filtered vs unfiltered:

- collision rate (should approach 0)
- success rate (should not crater — if it does, `alpha_gain` is too aggressive)
- mean `||u_safe - u_nom||` (intervention magnitude; ~0 away from the obstacle)
- fraction of steps with `delta > 0` (infeasibility rate)

Use **>= 500 episodes**. The trained PPO's unfiltered collision rate is ~5%, so at n=20
the confidence interval is uselessly wide.

Overlay trajectory plots for both.

**Expect a weak result here.** `pi` is already ~95% safe, so filtered-vs-unfiltered is
95% -> 99% and the improvement sits near the noise floor. This section is a regression
check, not the headline. The headline is 9b.

### 9b. Adversarial nominal policy — THIS IS THE HEADLINE RESULT

Theorem 2: the CBF-QP renders `{V <= 0}` forward-invariant under **any** new nominal
policy `pi_tilde`, not only the `pi` that `V` was trained on. This is the actual claim
worth demonstrating, and it is what the paper does — on the F-16 they *"apply an
adversarial nominal policy that commands the aircraft to dive nose-first into the
ground"*; on the double integrator they *"use a different nominal policy (i.e., zero
control) than the one used during training."*

Implement adversarial nominals and run each through the same filter, unchanged:

```python
def pi_adversarial(x):
    """Drive straight at the obstacle. Ignores the goal entirely."""
    bearing = np.arctan2(OBS_CENTER[1] - x[1], OBS_CENTER[0] - x[0])
    err = wrap_to_pi(bearing - x[2])
    return np.array([V_MAX, np.clip(K_P * err, -W_MAX, W_MAX)])

def pi_zero(x):
    return np.array([0.0, 0.0])
```

Report the same metrics. Expected:

| nominal | unfiltered collisions | filtered collisions |
|---|---|---|
| trained PPO | ~5% | ~1% |
| **adversarial** | **~100%** | **~0-2%** |
| zero control | ~0% | ~0% |

The adversarial row is the result. It shows the barrier certifies **arbitrary**
controllers, not just the one it was distilled from. Plot a side-by-side: the adversarial
nominal driving into the obstacle (red) vs the filtered trajectory sliding around it
(blue). That single figure is the paper's Fig. 7-right and it is the most legible thing
you will produce.

**Do not expect exactly 0%.** Structural reasons, all worth stating explicitly rather than
tuning away:
1. `V` is a learned approximation; every theorem is for the exact `V^{h,pi}`.
2. The CBF descent condition is continuous-time; you run at dt=0.1.
3. Starts sampled inside the obstacle already have `ell > 0` and are unsalvageable. As the
   paper notes for its own numbers: *"Since we may sample states in the true unsafe region,
   the optimal safety filter will not be able to achieve safety for all sampled states."*

Report 1-2% and explain it. Do not chase zero by inflating `alpha_gain`.

## 10. OPTIONAL — policy iteration (paper III-B)

Theorem 2: the forward-invariant set under the CBF-QP with `V^{h,pi}` and *any* new
nominal policy is a superset of `pi`'s. So the CBF-QP controller is an analytic policy
improvement. Take it as the new nominal `pi+`, retrain `V`, repeat. The paper uses
*"at most 3 iterations."*

Only attempt this after step 7 passes. Structure `collect.py` so `pi` is injectable.

---

## Order of work

1. `dynamics.py` + `ell.py`. **Test that `step_dynamics` matches `env.step()` state-for-state
   over 100 random steps.** Do this first — every downstream result is meaningless if the
   dynamics diverge from what PPO trained on.
2. `collect.py`. Plot a handful of trajectories to verify.
3. `model.py` + `train.py`. **Unit-test that the `lam=0` target reduces to eq. (15).**
4. `viz.py` — stop and inspect. Do not proceed past a failed plot 1.
5. `filter.py` (cvxpy), `eval.py`.
6. Port the QP to OSQP.

## Known limitation to state in any writeup

The paper is explicit: *"without verifying that the learned PNCBF satisfies the descent
condition (4b), we can not claim that the PNCBF satisfies the CBF conditions nor claim any
safety guarantees."* Every theorem here is for the exact `V^{h,pi}`. You have a neural
approximation. Verification requires NN verification tools, sampling, or a generalization
bound — none of which are in scope. Report empirical collision rates, not guarantees.

## Out of scope

Do not touch the G1, sdk2, ROS, or any hardware interface. Sim-only.
