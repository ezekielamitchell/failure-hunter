"""Deterministic simulator and auditable search primitives.

This file is embedded verbatim into the generated notebook, so the delivered
notebook runs independently in Colab. Importing this module runs no experiments.
"""

from collections import defaultdict
import numpy as np

SEED = 42
PARAMS = [
    ("wind_speed", 0, 8), ("wind_dir", 0, 360), ("gust_amp", 0, 4),
    ("gps_noise", 0, 6), ("compass_bias", -12, 12),
    ("dropout_start", 0, 150), ("dropout_duration", 0, 60),
    ("payload", 0, 1), ("battery_health", 0.85, 1.0),
]
NAMES = [p[0] for p in PARAMS]
LOW = np.array([p[1] for p in PARAMS], dtype=float)
HIGH = np.array([p[2] for p in PARAMS], dtype=float)
WAYPOINTS = np.array([[0, 0], [400, 0], [400, 300], [0, 300], [0, 0]], dtype=float)
AIRSPEED, LOOKAHEAD, DT, HORIZON = 12.0, 40.0, 0.5, 300.0
APPROVAL_LEG, ENDURANCE, GEOFENCE, RESERVE, TIME_LIMIT = 2, 300.0, 50.0, 0.15, 230.0
MODES = ["geofence", "energy", "time"]
NOISE = np.random.default_rng(0).standard_normal((int(HORIZON / DT), 2))
N_BITS, N_GENES, BUDGET = 12, len(PARAMS), 1000
BEHAVIOR_WIDTHS = np.array([10.0, 0.05, 10.0, 5.0])
SIMULATION_LEDGER = defaultdict(lambda: {"scenario_evaluations": 0, "batch_calls": 0})
ARRAY_KEYS = ("margin", "margins", "fail", "violations", "mode", "max_xte", "reserve", "time", "hold_time")


def route_distance(points, route=WAYPOINTS):
    """Distance to the nearest *finite* segment of the entire planned polyline."""
    points = np.atleast_2d(np.asarray(points, dtype=float))
    minimum_squared = np.full(len(points), np.inf)
    for start, end in zip(route[:-1], route[1:]):
        segment = end - start
        denominator = float(segment @ segment)
        if denominator == 0:
            closest = start
        else:
            fraction = np.clip(((points - start) @ segment) / denominator, 0.0, 1.0)
            closest = start + fraction[:, None] * segment
        minimum_squared = np.minimum(minimum_squared, np.sum((points - closest) ** 2, axis=1))
    return np.sqrt(minimum_squared)


def requirement_outcomes(max_xte, reserve, completion_time):
    """Independent inclusive requirements and their normalized safety margins."""
    max_xte, reserve, completion_time = np.broadcast_arrays(max_xte, reserve, completion_time)
    margins = np.column_stack(((GEOFENCE - max_xte) / GEOFENCE,
                              (reserve - RESERVE) / (1.0 - RESERVE),
                              (TIME_LIMIT - completion_time) / TIME_LIMIT))
    violations = np.column_stack((max_xte > GEOFENCE, reserve < RESERVE,
                                  completion_time > TIME_LIMIT))
    fail = violations.any(axis=1)
    margin = margins.min(axis=1)
    dominant = np.where(fail, margins.argmin(axis=1), -1)
    return margins, violations, fail, margin, dominant


def simulate(X, record=False, purpose="unspecified"):
    """Evaluate deterministic scenarios; increment actual scenario/batch counters.

    The controller tracks its active leg, but geofence distance is measured to
    the whole finite route. Arrival at the approval gate latches a hold while
    disconnected. Reconnection assumes immediate approval; no operator response
    latency is modeled. Holding freezes position and still consumes time/energy.
    Battery depletion is a requirement violation, not a dynamics stop condition.
    """
    X = np.atleast_2d(np.asarray(X, dtype=float))
    if X.ndim != 2 or X.shape[1] != N_GENES or not np.isfinite(X).all():
        raise ValueError("Scenarios must have nine finite numeric parameters.")
    n = len(X)
    SIMULATION_LEDGER[purpose]["scenario_evaluations"] += n
    SIMULATION_LEDGER[purpose]["batch_calls"] += 1
    wind_speed, wind_dir, gust, gps, bias, drop_start, drop_len, payload, health = X.T
    if np.any(health <= 0):
        raise ValueError("Battery health must be positive.")
    wind_unit = np.column_stack((np.cos(np.deg2rad(wind_dir)), np.sin(np.deg2rad(wind_dir))))
    cos_b, sin_b = np.cos(np.deg2rad(bias)), np.sin(np.deg2rad(bias))
    power = (1.0 + 0.3 * payload) / (ENDURANCE * health)
    pos, est = np.zeros((n, 2)), np.zeros((n, 2))
    leg = np.zeros(n, dtype=int)
    done, waiting = np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)
    t_done = np.full(n, HORIZON)
    max_xte, energy, hold_time = np.zeros(n), np.zeros(n), np.zeros(n)
    n_legs = len(WAYPOINTS) - 1
    if record:
        path, leg_trace, hold_trace, link_trace, move_trace = [pos.copy()], [], [], [], []
    for k in range(int(HORIZON / DT)):
        t = k * DT
        a = WAYPOINTS[np.minimum(leg, n_legs - 1)]
        b = WAYPOINTS[np.minimum(leg, n_legs - 1) + 1]
        length = np.linalg.norm(b - a, axis=1)
        unit = (b - a) / length[:, None]
        measured = pos + gps[:, None] * NOISE[k]
        est = measured if k == 0 else 0.8 * est + 0.2 * measured
        along = np.sum((est - a) * unit, axis=1)
        active = ~done
        reached = active & (along >= length - 10.0)
        link_down = (t >= drop_start) & (t < drop_start + drop_len)
        # Latch gate arrival: noisy estimates cannot resume movement or advance
        # the mission until the link returns. If connected, approval is immediate.
        waiting |= reached & (leg + 1 == APPROVAL_LEG) & link_down
        holding = active & waiting & link_down
        released = active & waiting & ~link_down
        advance = active & (reached | released) & ~holding
        leg = np.where(advance, leg + 1, leg)
        waiting &= ~advance
        finished = advance & (leg >= n_legs)
        done |= finished
        t_done = np.where(finished, t, t_done)
        active = ~done
        target = a + unit * np.minimum(along + LOOKAHEAD, length)[:, None]
        heading = target - est
        heading /= np.maximum(np.linalg.norm(heading, axis=1), 1e-9)[:, None]
        heading = np.column_stack((cos_b * heading[:, 0] - sin_b * heading[:, 1],
                                   sin_b * heading[:, 0] + cos_b * heading[:, 1]))
        wind = (wind_speed + gust * np.sin(2 * np.pi * t / 17.0))[:, None] * wind_unit
        velocity = AIRSPEED * heading + wind
        moving = active & ~holding & ~advance
        pos += np.where(moving[:, None], velocity * DT, 0.0)
        # Measure after integration, including the final active step. The initial
        # position lies on the route and therefore contributes exactly zero.
        current_distance = route_distance(pos)
        max_xte = np.where(active, np.maximum(max_xte, current_distance), max_xte)
        energy += np.where(active, power * DT, 0.0)
        hold_time += np.where(holding, DT, 0.0)
        if record:
            path.append(pos.copy())
            leg_trace.append(leg.copy())
            hold_trace.append(holding.copy())
            link_trace.append(link_down.copy())
            move_trace.append(moving.copy())
    reserve = 1.0 - energy
    margins, violations, fail, margin, mode = requirement_outcomes(max_xte, reserve, t_done)
    out = dict(margin=margin, margins=margins, fail=fail, violations=violations,
               mode=mode, max_xte=max_xte, reserve=reserve, time=t_done, hold_time=hold_time)
    if record:
        out.update(path=np.stack(path, axis=1), leg_trace=np.stack(leg_trace, axis=1),
                   holding_trace=np.stack(hold_trace, axis=1),
                   link_down_trace=np.stack(link_trace, axis=1),
                   moving_trace=np.stack(move_trace, axis=1),
                   path_times=np.arange(int(HORIZON / DT) + 1) * DT)
    return out


def random_scenarios(n, rng):
    return rng.uniform(LOW, HIGH, size=(n, N_GENES))


def features(X):
    X = np.atleast_2d(np.asarray(X, dtype=float))
    angle = np.deg2rad(X[:, 1])
    return np.column_stack((X[:, 0], np.sin(angle), np.cos(angle), X[:, 2:]))


FEATURE_NAMES = ["wind_speed", "wind_dir_sin", "wind_dir_cos"] + NAMES[2:]


def decode(pop):
    """12 bits/parameter; 4096 grid values in [low, high), as in the baseline."""
    pop = np.asarray(pop)
    if pop.ndim != 2 or pop.shape[1] != N_BITS * N_GENES or not np.isin(pop, [0, 1]).all():
        raise ValueError("Each individual must be a 108-bit row.")
    bits = pop.reshape(len(pop), N_GENES, N_BITS)
    integers = bits @ (2 ** np.arange(N_BITS - 1, -1, -1))
    return LOW + integers / 2 ** N_BITS * (HIGH - LOW)


def tournament(pop, scores, rng, k=3):
    best = rng.integers(len(pop))
    for ix in rng.integers(0, len(pop), k - 1):
        if scores[ix] < scores[best]:
            best = ix
    return pop[best]


def crossover(p1, p2, r_cross, rng):
    c1, c2 = p1.copy(), p2.copy()
    if rng.random() < r_cross:
        pt1, pt2 = sorted(rng.choice(np.arange(1, len(p1)), size=2, replace=False))
        c1[pt1:pt2], c2[pt1:pt2] = p2[pt1:pt2], p1[pt1:pt2]
    return c1, c2


def genetic_algorithm(objective, n_pop, n_gen, rng, r_cross=0.9, mut_scale=1.0):
    """Minimize a vectorized objective and retain every evaluated individual."""
    if n_pop < 2 or n_pop % 2 or n_gen < 1:
        raise ValueError("Use a positive generation count and an even population >= 2.")
    n_total = N_BITS * N_GENES
    r_mut = mut_scale / n_total
    if not 0 <= r_mut <= 1:
        raise ValueError("Invalid per-bit mutation probability.")
    pop = rng.integers(0, 2, (n_pop, n_total))
    seen_pop, seen_scores = [], []
    for _ in range(n_gen):
        scores = np.asarray(objective(decode(pop)), dtype=float)
        if scores.shape != (n_pop,) or not np.isfinite(scores).all():
            raise ValueError("Objective must return one finite score per individual.")
        seen_pop.append(pop.copy())
        seen_scores.append(scores.copy())
        selected = [tournament(pop, scores, rng) for _ in range(n_pop)]
        children = []
        for i in range(0, n_pop, 2):
            for child in crossover(selected[i], selected[i + 1], r_cross, rng):
                flips = rng.random(n_total) < r_mut
                children.append(np.where(flips, 1 - child, child))
        pop = np.asarray(children)
    return np.concatenate(seen_pop), np.concatenate(seen_scores)


class SimulationBudget:
    """Count actual evaluated rows, cache outcomes, and prohibit budget overruns."""
    def __init__(self, budget=BUDGET, purpose="hunter"):
        self.budget, self.purpose = budget, purpose
        self.evaluations, self.calls, self.records = 0, 0, []

    def evaluate(self, X):
        if self.evaluations + len(X) > self.budget:
            raise RuntimeError("Simulator budget would be exceeded.")
        before = SIMULATION_LEDGER[self.purpose]["scenario_evaluations"]
        result = simulate(X, purpose=self.purpose)
        actual = SIMULATION_LEDGER[self.purpose]["scenario_evaluations"] - before
        assert actual == len(X)
        self.evaluations += actual
        self.calls += 1
        self.records.append(result)
        return result

    def finish(self, surrogate_evaluations=0):
        assert self.evaluations == self.budget, (self.evaluations, self.budget)
        result = {key: np.concatenate([row[key] for row in self.records]) for key in ARRAY_KEYS}
        result["accounting"] = dict(simulator_evaluations=self.evaluations,
                                    simulator_calls=self.calls,
                                    surrogate_evaluations=surrogate_evaluations)
        return result


def hunt_random(seed, purpose="main_random"):
    rng = np.random.default_rng(seed)
    bits = rng.integers(0, 2, (BUDGET, N_BITS * N_GENES))
    X = decode(bits)
    budget = SimulationBudget(purpose=purpose)
    budget.evaluate(X)
    return bits, X, budget.finish()


def hunt_ga_sim(seed, n_pop=50, n_gen=20, mut_scale=1.0, purpose="main_ga_sim"):
    if n_pop * n_gen != BUDGET:
        raise ValueError("Population x generations must equal the 1000-simulation budget.")
    budget = SimulationBudget(purpose=purpose)
    bits, scores = genetic_algorithm(lambda X: budget.evaluate(X)["margin"], n_pop, n_gen,
                                     np.random.default_rng(seed), mut_scale=mut_scale)
    result = budget.finish()  # Reuse the recorded fitness outcomes: no replay.
    assert np.array_equal(scores, result["margin"])
    return bits, decode(bits), result


def hunt_ga_model(seed, model, n_pop=100, n_gen=60, purpose="main_ga_model"):
    surrogate_evaluations = 0

    def predicted_pass(X):
        nonlocal surrogate_evaluations
        surrogate_evaluations += len(X)
        return 1.0 - model.predict_proba(features(X))[:, 1]

    bits, scores = genetic_algorithm(predicted_pass, n_pop, n_gen, np.random.default_rng(seed))
    _, first = np.unique(bits, axis=0, return_index=True)
    order = first[np.argsort(scores[first], kind="stable")][:BUDGET]
    if len(order) != BUDGET:
        raise RuntimeError("Surrogate search produced fewer than 1000 unique candidates.")
    bits = bits[order]
    X = decode(bits)
    budget = SimulationBudget(purpose=purpose)
    budget.evaluate(X)
    result = budget.finish(surrogate_evaluations)
    result["fitness"] = scores[order]
    return bits, X, result


def distinct_failures(pop_bits, fail):
    """Exact-distinct *failing inputs*, not distinct causal failure mechanisms."""
    seen, count, curve = set(), 0, []
    for bits, failed in zip(pop_bits, fail):
        key = np.asarray(bits, dtype=np.uint8).tobytes()
        if failed and key not in seen:
            seen.add(key)
            count += 1
        curve.append(count)
    return np.asarray(curve, dtype=int)


def exact_failure_mask(bits, fail):
    _, first = np.unique(bits, axis=0, return_index=True)
    keep = np.zeros(len(bits), dtype=bool)
    keep[first] = True
    return keep & fail


def spread(X):
    """Mean normalized marginal std; direction is linear here, not circular."""
    if len(X) < 2:
        return 0.0
    return float(((X - LOW) / (HIGH - LOW)).std(axis=0).mean())


def violation_summary(violations):
    violations = np.asarray(violations, dtype=bool)
    signatures = defaultdict(int)
    for flags in violations:
        if flags.any():
            signatures["+".join(name for name, flag in zip(MODES, flags) if flag)] += 1
    return dict(sorted(signatures.items()))


def behavior_bin_count(outcomes, mask, scale=1.0):
    """Occupied outcome bins plus violation flags; a coarseness-dependent proxy."""
    outcomes_matrix = np.column_stack([outcomes[key][mask] for key in ("max_xte", "reserve", "time", "hold_time")])
    if len(outcomes_matrix) == 0:
        return 0
    bins = np.floor(outcomes_matrix / (BEHAVIOR_WIDTHS * scale)).astype(np.int64)
    keys = np.column_stack((outcomes["violations"][mask].astype(np.int64), bins))
    return int(len(np.unique(keys, axis=0)))


def summarize_run(seed, bits, X, r):
    keep = exact_failure_mask(bits, r["fail"])
    curve = distinct_failures(bits, r["fail"])
    flags, modes = r["violations"][keep], r["mode"][keep]
    signatures = violation_summary(flags)
    summary = dict(seed=int(seed), found=int(keep.sum()), raw_failures=int(r["fail"].sum()),
                   unique_inputs=int(len(np.unique(bits, axis=0))), spread=spread(X[keep]),
                   by_requirement={name: int(flags[:, j].sum()) for j, name in enumerate(MODES)},
                   by_dominant_requirement={name: int((modes == j).sum()) for j, name in enumerate(MODES)},
                   violation_signatures=signatures, signature_count=len(signatures),
                   behavior_bins={name: behavior_bin_count(r, keep, scale)
                                  for name, scale in (("half", .5), ("base", 1.0), ("double", 2.0))},
                   **r["accounting"])
    assert int(curve[-1]) == summary["found"]
    assert sum(summary["by_dominant_requirement"].values()) == summary["found"]
    return summary, curve, keep


def summarize_method(summaries):
    found = [row["found"] for row in summaries]
    signatures = defaultdict(int)
    for row in summaries:
        for signature, count in row["violation_signatures"].items():
            signatures[signature] += count
    out = dict(found_per_run=found, mean=float(np.mean(found)), std=float(np.std(found)),
               spread=float(np.mean([row["spread"] for row in summaries])),
               spread_per_run=[row["spread"] for row in summaries],
               unique_inputs_per_run=[row["unique_inputs"] for row in summaries],
               raw_failures_per_run=[row["raw_failures"] for row in summaries],
               simulator_evaluations_per_run=[row["simulator_evaluations"] for row in summaries],
               simulator_calls_per_run=[row["simulator_calls"] for row in summaries],
               surrogate_evaluations_per_run=[row["surrogate_evaluations"] for row in summaries],
               by_requirement={name: sum(row["by_requirement"][name] for row in summaries) for name in MODES},
               by_dominant_requirement={name: sum(row["by_dominant_requirement"][name] for row in summaries) for name in MODES},
               violation_signatures=dict(sorted(signatures.items())),
               signatures_per_run=[row["signature_count"] for row in summaries],
               per_run=summaries)
    out["behavior_bins"] = {}
    for name, scale in (("half", .5), ("base", 1.), ("double", 2.)):
        counts = [row["behavior_bins"][name] for row in summaries]
        out["behavior_bins"][name] = dict(widths=(BEHAVIOR_WIDTHS * scale).tolist(),
                                         counts_per_run=counts, mean=float(np.mean(counts)),
                                         std=float(np.std(counts)))
    return out


def single_outcome(X, result, index=0):
    values = {name: float(value) for name, value in zip(NAMES, np.asarray(X).reshape(-1, N_GENES)[index])}
    values.update({key: float(result[key][index]) for key in ("margin", "max_xte", "reserve", "time", "hold_time")})
    values["fail"] = bool(result["fail"][index])
    values["violated_requirements"] = [name for name, flag in zip(MODES, result["violations"][index]) if flag]
    values["dominant_requirement"] = MODES[int(result["mode"][index])] if result["fail"][index] else None
    return values


def experiment_config():
    return {
        "seed": SEED,
        "parameters": [{"name": name, "low": float(low), "high": float(high)} for name, low, high in PARAMS],
        "simulator": {"route": WAYPOINTS.tolist(), "airspeed": AIRSPEED,
                      "lookahead": LOOKAHEAD, "dt": DT, "horizon": HORIZON,
                      "approval_leg": APPROVAL_LEG, "endurance": ENDURANCE,
                      "geofence": GEOFENCE, "reserve": RESERVE, "time_limit": TIME_LIMIT,
                      "waypoint_arrival_tolerance": 10.0, "estimate_current_weight": 0.2,
                      "gust_period": 17.0, "payload_power_coefficient": 0.3,
                      "noise_seed": 0, "noise_policy": "one fixed sequence shared by all scenarios",
                      "geofence_definition": "distance to nearest finite segment of whole planned route",
                      "approval_policy": "latched hold while link down; immediate approval on reconnection"},
        "split": {"train": 0.6, "valid": 0.2, "test": 0.2, "stratified": True, "seed": SEED},
        "model": {"decision_threshold": 0.5, "selection_metric": "validation average_precision",
                  "scaler_fit": "training partition only", "logistic_max_iter": 1000,
                  "hidden_layers": [[32], [64, 64], [128, 64, 32]],
                  "alphas": [0.0001, 0.01], "learning_rates": [0.001, 0.01],
                  "activation": "relu", "solver": "adam", "max_iter": 300,
                  "early_stopping": True, "validation_fraction": 0.1,
                  "early_stopping_metric": "accuracy", "n_iter_no_change": 15,
                  "seed": SEED},
        "ga": {"bits_per_parameter": N_BITS, "bits_per_individual": N_BITS * N_GENES,
               "decoded_upper_bound_exclusive": True, "budget": BUDGET, "seeds": [1, 2, 3, 4, 5],
               "direct_population": 50, "direct_generations": 20,
               "surrogate_population": 100, "surrogate_generations": 60,
               "crossover_probability": 0.9, "crossover_points": 2, "tournament_size": 3,
               "baseline_mutation_scale": 1.0, "baseline_mutation_probability": 1.0 / (N_BITS * N_GENES),
               "grid": [[20, 50], [50, 20], [100, 10]], "mutation_scales": [0.5, 1.0, 3.0],
               "elitism": False},
        "diversity": {"outcomes": ["max_xte", "reserve", "time", "hold_time"],
                      "base_widths": BEHAVIOR_WIDTHS.tolist(), "scales": [0.5, 1.0, 2.0],
                      "flags_in_bin_key": True, "bin_function": "floor(outcome / width)",
                      "std_ddof": 0,
                      "spread_definition": "mean across runs of mean normalized parameter std within each run"},
    }
