import numpy as np
import scipy.sparse as sp
from scipy.optimize import brentq
from scipy.sparse.linalg import spsolve

__all__ = [
    "FVM_HodgkinHuxley",
    "compute_resting_state",
    "build_morphology",
    "get_probe_node",
    "run_hh_simulation",
    "compute_ionic_currents",
]


class FVM_HodgkinHuxley:
    def __init__(self, axial_sum):
        self.axial_sum = np.asarray(axial_sum, dtype=float)
        self.num_nodes = len(self.axial_sum)

    @staticmethod
    def _rate_fractional(v, A, V_shift, K, eps):
        neg_u = np.clip(-(v + V_shift) / K, -500.0, 500.0)
        return A * (v + V_shift) / (-np.expm1(neg_u) + eps)

    @staticmethod
    def _rate_exponential(v, A, V_shift, K):
        neg_u = np.clip(-(v + V_shift) / K, -500.0, 500.0)
        return A * np.exp(neg_u)

    @staticmethod
    def _rate_inverse_sigmoid(v, A, V_shift, K):
        neg_u = np.clip(-(v + V_shift) / K, -500.0, 500.0)
        return A / (1.0 + np.exp(neg_u))

    @classmethod
    def gating_rates(cls, V, p):
        """Computes (m_inf, sum_m), (h_inf, sum_h), and (n_inf, sum_n) at voltage V and temperature T."""
        T = p.get("T")
        temp = 6.3 if T is None else float(T)
        phi = 3.0 ** ((temp - 6.3) / 10.0)

        alpha_m = cls._rate_fractional(V, *p["alpha_m"])
        beta_m  = cls._rate_exponential(V, *p["beta_m"])
        m_inf   = alpha_m / (alpha_m + beta_m)
        sum_m   = phi * (alpha_m + beta_m)

        alpha_h = cls._rate_exponential(V, *p["alpha_h"])
        beta_h  = cls._rate_inverse_sigmoid(V, *p["beta_h"])
        h_inf   = alpha_h / (alpha_h + beta_h)
        sum_h   = phi * (alpha_h + beta_h)

        alpha_n = cls._rate_fractional(V, *p["alpha_n"])
        beta_n  = cls._rate_exponential(V, *p["beta_n"])
        n_inf   = alpha_n / (alpha_n + beta_n)
        sum_n   = phi * (alpha_n + beta_n)

        return (m_inf, sum_m), (h_inf, sum_h), (n_inf, sum_n)

    def step(self, V, gating_vars, p, I_ext, dt):
        m, h, n = gating_vars[:, 0], gating_vars[:, 1], gating_vars[:, 2]

        # Rush-Larsen exact exponential integration
        (m_inf, sum_m), (h_inf, sum_h), (n_inf, sum_n) = self.gating_rates(V, p)
        m_new = m_inf + (m - m_inf) * np.exp(-dt * sum_m)
        h_new = h_inf + (h - h_inf) * np.exp(-dt * sum_h)
        n_new = n_inf + (n - n_inf) * np.exp(-dt * sum_n)

        gating_vars_new = np.column_stack([m_new, h_new, n_new])

        # Eqs. 10-14 in Ashraf et al., 2026
        g_Na_eff = p["g_Na"] * (m_new**3) * h_new
        g_K_eff  = p["g_K"]  * (n_new**4)
        g_L_eff  = p["g_L"]

        g_total  = g_Na_eff + g_K_eff + g_L_eff
        I_linear = (
            g_Na_eff * p["E_Na"]
            + g_K_eff * p["E_K"]
            + g_L_eff * p["E_L"]
        )

        # Construct diagonal (a_P) and right-hand side vector (b_P)
        a_P = 1.0 + (dt / p["C_m"]) * (self.axial_sum + g_total)
        b_P = V + (dt / p["C_m"]) * (I_linear + I_ext)

        return a_P, b_P, gating_vars_new


def compute_resting_state(params):
    """
    Infers the resting membrane potential V_rest (mV) and steady-state gating
    variables (m_inf, h_inf, n_inf) where net transmembrane ionic current is zero.
    """
    def net_ionic_current(v):
        (m_inf, _), (h_inf, _), (n_inf, _) = FVM_HodgkinHuxley.gating_rates(v, params)
        i_na = params["g_Na"] * (m_inf**3) * h_inf * (v - params["E_Na"])
        i_k  = params["g_K"]  * (n_inf**4) *         (v - params["E_K"])
        i_l  = params["g_L"]  *                      (v - params["E_L"])
        return i_na + i_k + i_l

    v_low = min(params["E_K"], params["E_Na"], params["E_L"]) - 20.0
    v_high = max(params["E_K"], params["E_Na"], params["E_L"]) + 20.0
    v_rest = float(brentq(net_ionic_current, v_low, v_high))

    (m_inf, _), (h_inf, _), (n_inf, _) = FVM_HodgkinHuxley.gating_rates(v_rest, params)
    return v_rest, (float(m_inf), float(h_inf), float(n_inf))


def build_morphology(sections, num_nodes=800, radius=0.0238, Ri=35.4):
    """
    Compiles a section tree defined by physical branch `length` (cm) and total
    compartment count (`num_nodes`) into flat FVM arrays and sparse graph connectivity.
    Derives uniform `dx` internally from combined model length and total node count,
    allocating equal-sized compartments proportionally across branches.

    Parameters
    ----------
    sections : list of dict
        Each dict specifies {'name': str, 'length': float (cm)}, with optional
        'has_connection': 'parent' | 'daughter' | None and
        'connection': str or None (name of the linked section).
    num_nodes : int
        Total number of equal-sized control volumes across the entire morphology.
    radius : float
        Uniform axon radius (cm).
    Ri : float
        Axoplasmic resistivity (ohm*cm).
    """
    if not sections:
        raise ValueError("`sections` must contain at least one section.")

    total_nodes = int(num_nodes)
    if total_nodes <= 0:
        raise ValueError(f"`num_nodes` must be > 0 (got {num_nodes}).")

    section_names = [sec["name"] for sec in sections]
    if len(set(section_names)) != len(section_names):
        raise ValueError("Section names in `sections` must be unique.")
    name_set = set(section_names)

    total_length = 0.0
    for sec in sections:
        name = sec["name"]
        length = float(sec["length"])
        if length <= 0.0:
            raise ValueError(f"Section '{name}' must have length > 0 (got {length}).")
        total_length += length

        role = sec.get("has_connection", None)
        target = sec.get("connection", None)
        if role not in ("parent", "daughter", None):
            raise ValueError(
                f"Section '{name}' has invalid has_connection={role!r}; "
                "expected 'parent', 'daughter', or None."
            )
        if role is None and target is not None:
            raise ValueError(
                f"Section '{name}' specifies connection={target!r} while has_connection is None."
            )
        if role is not None:
            if not target or target not in name_set:
                raise ValueError(
                    f"Section '{name}' has has_connection={role!r} with unknown connection={target!r}."
                )
            if target == name:
                raise ValueError(f"Section '{name}' cannot connect to itself.")

    if total_nodes < len(sections):
        raise ValueError(
            f"`num_nodes` ({total_nodes}) must be at least the number of sections ({len(sections)})."
        )

    dx = total_length / total_nodes
    ## Double-checking the units here
    g_axial = 1000 * radius / (2.0 * Ri * dx**2)
    #g_axial = radius / (2.0 * Ri * dx**2)

    section_node_counts = []
    assigned_nodes = 0
    for idx, sec in enumerate(sections):
        length = float(sec["length"])
        if idx < len(sections) - 1:
            n = max(1, int(round(length / dx)))
            remaining_sections = len(sections) - idx - 1
            n = min(n, total_nodes - assigned_nodes - remaining_sections)
            assigned_nodes += n
        else:
            n = total_nodes - assigned_nodes
        section_node_counts.append(n)

    section_slices = {}
    section_lengths = {}
    section_start_node = {}
    section_end_node = {}
    undirected_edges = []
    seen_pairs = set()

    def add_undirected_edge(u, v):
        if u == v:
            return
        pair = (u, v) if u < v else (v, u)
        if pair not in seen_pairs:
            seen_pairs.add(pair)
            undirected_edges.append((u, v))

    node_cursor = 0
    for sec, n in zip(sections, section_node_counts):
        name = sec["name"]
        length = float(sec["length"])

        start, end = node_cursor, node_cursor + n
        section_slices[name] = slice(start, end)
        section_lengths[name] = length
        section_start_node[name] = start
        section_end_node[name] = end - 1

        for k in range(start, end - 1):
            add_undirected_edge(k, k + 1)

        node_cursor = end

    for sec in sections:
        name = sec["name"]
        role = sec.get("has_connection", None)
        target = sec.get("connection", None)
        if role == "daughter":
            add_undirected_edge(section_start_node[name], section_end_node[target])
        elif role == "parent":
            add_undirected_edge(section_end_node[name], section_start_node[target])

    final_num_nodes = node_cursor
    edge_rows, edge_cols = [], []
    degrees = np.zeros(final_num_nodes, dtype=int)

    for i, j in undirected_edges:
        edge_rows.extend([i, j])
        edge_cols.extend([j, i])
        degrees[i] += 1
        degrees[j] += 1

    return {
        "num_nodes": final_num_nodes,
        "dx": dx,
        "length": total_length,
        "section_lengths": section_lengths,
        "radius": radius,
        "Ri": Ri,
        "g_axial": g_axial,
        "axial_sum": degrees * g_axial,
        "degrees": degrees,
        "edge_rows": np.array(edge_rows, dtype=int),
        "edge_cols": np.array(edge_cols, dtype=int),
        "edge_g": np.full(len(edge_rows), g_axial, dtype=float),
        "section_slices": section_slices,
    }



def get_probe_node(morph, section_name, fraction=0.5):
    """Returns the node index at a fractional distance [0, 1] along a named section."""
    s = morph["section_slices"][section_name]
    n = s.stop - s.start
    offset = min(max(int(round(fraction * (n - 1))), 0), n - 1)
    return s.start + offset


def run_hh_simulation(
    morph,
    params,
    clamp_protocols=None,
    current_protocols=None,
    t_max=40.0,
    dt=0.01,
    absorbing_nodes=None,
):
    """
    Runs a semi-implicit FVM Hodgkin-Huxley simulation on a compiled morphology.
    Initial resting voltage and gating variables are inferred automatically from `params`.
    """
    clamp_protocols = clamp_protocols or []
    current_protocols = current_protocols or []
    absorbing_nodes = list(absorbing_nodes) if absorbing_nodes else []

    num_nodes = morph["num_nodes"]
    steps = int(t_max / dt)

    # Infer equilibrium resting state directly from parameter set
    v_rest, (m_rest, h_rest, n_rest) = compute_resting_state(params)

    edge_rows = morph["edge_rows"]
    edge_cols = morph["edge_cols"]
    base_off_diag_vals = -(dt / params["C_m"]) * morph["edge_g"]

    # Pre-assemble static off-diagonal CSC matrix (with absorbing boundaries applied)
    static_vals = base_off_diag_vals.copy()
    if absorbing_nodes:
        static_vals[np.isin(edge_rows, absorbing_nodes)] = 0.0
    A_off_base = sp.csc_matrix(
        (static_vals, (edge_rows, edge_cols)),
        shape=(num_nodes, num_nodes),
    )

    solver = FVM_HodgkinHuxley(morph["axial_sum"])

    V = np.full(num_nodes, v_rest)
    gating_vars = np.column_stack([
        np.full(num_nodes, m_rest),
        np.full(num_nodes, h_rest),
        np.full(num_nodes, n_rest),
    ])

    history_V = np.zeros((steps, num_nodes))
    history_gating = np.zeros((steps, num_nodes, 3))
    time_track = np.arange(steps) * dt

    for step in range(steps):
        t = time_track[step]

        # Build external current density vector (uA/cm^2) for active current pulses
        I_ext = np.zeros(num_nodes)
        for t_start, t_end, node_indices, i_amp in current_protocols:
            if t_start <= t <= t_end:
                I_ext[node_indices] += i_amp

        a_P, b_P, gating_vars = solver.step(V, gating_vars, params, I_ext, dt)

        # Enforce static absorbing boundaries pinned to inferred v_rest
        for idx in absorbing_nodes:
            a_P[idx] = 1.0
            b_P[idx] = v_rest

        # Collect active voltage clamps at current time t
        clamped_nodes = []
        clamped_targets = []
        for t_start, t_end, node_indices, clamp_v in clamp_protocols:
            if t_start <= t <= t_end:
                clamped_nodes.extend(node_indices)
                clamped_targets.extend([clamp_v] * len(node_indices))

        if clamped_nodes:
            vals = static_vals.copy()
            vals[np.isin(edge_rows, clamped_nodes)] = 0.0
            A_off = sp.csc_matrix(
                (vals, (edge_rows, edge_cols)),
                shape=(num_nodes, num_nodes),
            )
            for idx, clamp_v in zip(clamped_nodes, clamped_targets):
                a_P[idx] = 1.0
                b_P[idx] = clamp_v
            A = A_off + sp.diags(a_P, format="csc")
        else:
            A = A_off_base + sp.diags(a_P, format="csc")

        V = spsolve(A, b_P)

        history_V[step] = V
        history_gating[step] = gating_vars

    return {
        "time": time_track,
        "V": history_V,
        "gating_vars": history_gating,
        "v_rest": v_rest,
        "dt": dt,
        "morph": morph,
        "params": params,
    }


def compute_ionic_currents(result, node_idx):
    """Computes transmembrane current densities (uA/cm^2) at a given node from a result dict."""
    v = result["V"][:, node_idx]
    m = result["gating_vars"][:, node_idx, 0]
    h = result["gating_vars"][:, node_idx, 1]
    n = result["gating_vars"][:, node_idx, 2]
    p = result["params"]

    i_na = p["g_Na"] * (m**3) * h * (v - p["E_Na"])
    i_k  = p["g_K"]  * (n**4) *     (v - p["E_K"])
    i_l  = p["g_L"]  *              (v - p["E_L"])

    return {
        "I_Na": i_na,
        "I_K": i_k,
        "I_L": i_l,
        "I_total": i_na + i_k + i_l,
    }