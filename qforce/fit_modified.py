# --- helpers (put near top of your fit.py) ---
import numpy as np
from collections import defaultdict
from sklearn.linear_model import ElasticNet,Lasso
from ase.units import kB as KB, kJ as KJ, mol as MOL

# fixed 0-based atom indices for φ and ψ
PHI_IDX = (1, 3, 4, 6)
PSI_IDX = (3, 4, 6, 8)

def dihedral_deg(coords, i, j, k, l):
    """coords in Å or nm; returns dihedral in (-180, 180] degrees."""
    r1, r2, r3, r4 = coords[i], coords[j], coords[k], coords[l]
    b1 = r2 - r1; b2 = r3 - r2; b3 = r4 - r3
    b2n = b2 / np.linalg.norm(b2)
    v = b1 - np.dot(b1, b2n) * b2n
    w = b3 - np.dot(b3, b2n) * b2n
    x = np.dot(v, w)
    y = np.dot(np.cross(b2n, v), w)
    ang = np.degrees(np.arctan2(y, x))
    if np.isclose(ang, -180.0): ang = 180.0
    return float(ang)

def phi_psi_from_coords(coords):
    return dihedral_deg(coords, *PHI_IDX), dihedral_deg(coords, *PSI_IDX)

# 15° binning on (-165..180] → 24×24 tiles
PHI_PSI_STEP = 15.0
N_BINS = 24
def wrap180(a):
    w = ((a + 180.0) % 360.0) - 180.0
    return 180.0 if np.isclose(w, -180.0) else w
def tile_index_15(a_deg):
    a = wrap180(a_deg)
    idx = int(np.round((a + 165.0) / PHI_PSI_STEP))
    return max(0, min(N_BINS - 1, idx))
def tile_of(phi_deg, psi_deg):
    return (tile_index_15(phi_deg), tile_index_15(psi_deg))

def MAD(x):
    if x.size == 0: return 1.0
    med = np.median(x)
    return float(np.median(np.abs(x - med)) + 1e-12)
def _as_bond_pairs(atomids):
    """
    Normalize many shapes to (n_bonds, 2):
      - (n,2), (2,n), flat length 2n, list/tuple of pairs, or a single pair.
    """
    arr = np.asarray(atomids)
    if arr.ndim == 2:
        if arr.shape[1] == 2:           # (n,2)
            return arr.astype(int)
        if arr.shape[0] == 2:           # (2,n)
            return arr.T.astype(int)
    if arr.ndim == 1:
        if arr.size == 2:               # single pair
            return arr.reshape(1, 2).astype(int)
        if arr.size % 2 == 0:           # flat 2n -> (n,2)
            return arr.reshape(-1, 2).astype(int)
    # lists/tuples of pairs?
    if isinstance(atomids, (list, tuple)):
        try:
            a = np.array(atomids, dtype=int)
            return _as_bond_pairs(a)
        except Exception:
            pass
    raise TypeError(f"Unsupported atomids shape: {type(atomids)}, {getattr(arr,'shape',None)}")

def find_zero_length_bonds(coords, mol, tol=1e-8):
    bad = []
    from .molecule.bond_and_angle_terms import MorseBondTerm
    for term in mol.terms:
        if isinstance(term, MorseBondTerm):
            try:
                pairs = _as_bond_pairs(term.atomids)
            except TypeError:
                continue  # skip unknown term shapes
            for i, j in pairs:
                rij = coords[int(j)] - coords[int(i)]
                if np.linalg.norm(rij) < tol:
                    bad.append((int(i), int(j)))
    return bad



# ============================================================
# REQUIRED: calc_forces / calc_hessian as in your original API
# ============================================================

def calc_forces(coords, mol):
    """
    For each displacement, calculate forces from all terms.
    Returns:
      energies: (n_fit_terms+1,)
      force: (n_fit_terms+1, n_atoms, 3)
    """
    energies = np.zeros(mol.terms.n_fitted_terms + 1)
    force = np.zeros((mol.terms.n_fitted_terms + 1, mol.topo.n_atoms, 3))
    for term in mol.terms:
        term.do_fitting(coords, energies, force)
    return energies, force

def calc_hessian(coords, mol, h=1e-5):
    coords = np.array(coords, float).copy()
    n = mol.topo.n_atoms
    full_hessian = np.zeros((3*n, 3*n, mol.terms.n_fitted_terms+1))
    with mol.terms.add_ignore('charge_flux'):
        for a in range(n):
            for xyz in range(3):
                old = coords[a, xyz]
                coords[a, xyz] = old + h
                _, f_plus = calc_forces(coords, mol)
                coords[a, xyz] = old - h
                _, f_minus = calc_forces(coords, mol)
                coords[a, xyz] = old
                diff = - (f_plus - f_minus) / (2*h)
                full_hessian[a*3+xyz] = diff.reshape(mol.terms.n_fitted_terms+1, 3*n).T
    return full_hessian
# ==========================
# Main multi_fit with tiles
# ==========================
# --- drop-in replacement for multi_fit ---
def multi_fit(logger, config, mol, structs):
    """
    Build linear system with:
      - Hessian rows (as you do),
      - Energy rows with tile-local φ/ψ referencing,
      - Force rows (+ one energy row per gradient structure).
    Weighted by tile equalizer × Boltzmann(local ΔE), with row-type balancing.
    """
    A, B, weights, row_types = [], [], [], []  # row_types in {"E","F","H"}
    # ===== Hessian block (original logic, plus zero-length-bond guard, plus capture for return) =====
    logger.info("Calculating MM Hessian contributions ...")

    nfit = mol.terms.n_fitted_terms
    qm_ref = None                          # <- remember which Hessian structure is our reference
    full_md_hessian_rows_ref = None        # <- per-element (nfit,) rows for that ONE structure
    qm_hessian_ref = None                  # <- the matching QM packed vector for that ONE structure

    for weight_H, qm in structs.hessitr():
        coords = np.array(qm.coords, float).copy()
        bad = find_zero_length_bonds(coords, mol)
        if bad:
            logger.warning(f"Skipping Hessian for structure with zero-length bonds: {bad}")
            continue

        # pick the first good Hessian structure as the reference
        if qm_ref is None:
            qm_ref = qm
            full_md_hessian_rows_ref = []
            qm_hessian_ref = np.copy(qm.hessian)

        h_rows, non_fit = [], []
        qm_hess = np.copy(qm.hessian)      # this one may be filtered for fitting
        full_md_hessian = calc_hessian(coords, mol)
        n3 = mol.topo.n_atoms * 3
        count = 0

        for i in range(n3):
            for j in range(i + 1):
                hes = (full_md_hessian[i, j] + full_md_hessian[j, i]) / 2
                drop = (all(h == 0 for h in hes) or
                        (count < len(qm_hess) and abs(qm_hess[count]) < 1e-4))

                # capture EXACTLY ONE structure’s rows: only when this qm is the reference
                if qm is qm_ref:
                    full_md_hessian_rows_ref.append(np.zeros(nfit) if drop else hes[:-1])

                # training rows (original behavior): skip dropped elements
                if drop:
                    if count < len(qm_hess):
                        qm_hess = np.delete(qm_hess, count)
                    # no count++ here
                else:
                    count += 1
                    h_rows.append(hes[:-1])
                    non_fit.append(hes[-1])

        if h_rows:
            diff = qm_hess - np.array(non_fit)
            A += h_rows
            B += list(diff)
            weights += [weight_H] * diff.size
            row_types += ["H"] * diff.size



    # ===== Pass 1: collect energy items & per-tile refs =====
    logger.info("Collecting energy structures and building tile-local refs ...")
    energy_items = []  # dict(qm, mm_energy, tile, base_w, phi, psi)
    by_tile = defaultdict(list)

    for base_w_E, qmen in structs.enitr():
        mmE_i, _ = calc_forces(np.array(qmen.coords, float), mol)
        phi_deg, psi_deg = phi_psi_from_coords(qmen.coords)
        t = tile_of(phi_deg, psi_deg)
        d = dict(qm=qmen, mm_energy=mmE_i, tile=t, base_w=base_w_E, phi=phi_deg, psi=psi_deg)
        energy_items.append(d); by_tile[t].append(d)

    if not energy_items:
        raise RuntimeError("No energy structures from structs.enitr().")

    # tile-local QM minimum as reference
    ref = {t: min(lst, key=lambda d: d["qm"].energy) for t, lst in by_tile.items()}

    # ===== Collect gradient items for tile stats =====
    grad_items = []
    for base_w_F, qmgrad in structs.graditr(select='fit'):
        phi_deg, psi_deg = phi_psi_from_coords(qmgrad.coords)
        t = tile_of(phi_deg, psi_deg)
        grad_items.append(dict(obj=qmgrad, base_w=base_w_F, tile=t, phi=phi_deg, psi=psi_deg))

    # ===== Tile counts & equalizer =====
    tile_counts = defaultdict(int)
    for d in energy_items: tile_counts[d["tile"]] += 1
    for g in grad_items:   tile_counts[g["tile"]] += 1
    N_total = sum(tile_counts.values())
    T_tiles = max(1, len(tile_counts))
    def w_tile_of(t): return np.sqrt(N_total / (T_tiles * tile_counts[t] + 1e-12))

    # ===== Boltzmann weighting constants =====
    T_weight = 500.0  # K
    kBT = (KB / KJ) * MOL * T_weight
    w_min = 0.05
    w_cap = None  # e.g., 10*np.median(structure_weights) if you want a hard cap

    # ===== Energy rows (tile-local) =====
    logger.info("Adding tile-local energy equations ...")
    for d in energy_items:
        qmen, mmE_i, t = d["qm"], d["mm_energy"], d["tile"]
        r = ref[t]
        # A row: per-term diff within tile; B: local ΔE minus non-fit baseline diff
        A.append(mmE_i[:-1] - r["mm_energy"][:-1])
        B.append((qmen.energy - r["qm"].energy) - (mmE_i[-1] - r["mm_energy"][-1]))
        # structure weight
        dE_local = qmen.energy - r["qm"].energy
        wB = min(1.0, np.exp(-dE_local / max(kBT, 1e-12)))
        w_struct = max(wB, w_min) * w_tile_of(t) * d["base_w"]
        if w_cap is not None: w_struct = min(w_struct, w_cap)
        weights.append(w_struct); row_types.append("E")

    # ===== Force rows (+ one energy row per grad struct) =====
    logger.info("Adding force equations and per-structure energy rows ...")
    factor_e = structs.energy_weight / structs.gradient_weight

    for g in grad_items:
        qmgrad, t = g["obj"], g["tile"]
        mmE, mmF = calc_forces(np.array(qmgrad.coords, float), mol)
        mmF *= -1
        mmF = mmF.reshape(mol.terms.n_fitted_terms + 1, mol.topo.n_atoms * 3)

        # reference for this tile (fallback: global lowest energy among energy_items)
        if t in ref:
            r = ref[t]; dE_local = qmgrad.energy - r["qm"].energy
        else:
            r = min(energy_items, key=lambda d: d["qm"].energy)
            dE_local = qmgrad.energy - r["qm"].energy

        wB = min(1.0, np.exp(-dE_local / max(kBT, 1e-12)))
        w_struct = max(wB, w_min) * w_tile_of(t) * g["base_w"]
        if w_cap is not None: w_struct = min(w_struct, w_cap)

        # force rows
        A += list(mmF[:-1].T)
        B += list(qmgrad.gradient.flatten() - mmF[-1])
        weights += [w_struct] * qmgrad.gradient.size
        row_types += ["F"] * qmgrad.gradient.size

        # add an energy row for this same structure (tile-local)
        A.append(mmE[:-1] - r["mm_energy"][:-1])
        B.append((qmgrad.energy - r["qm"].energy) - (mmE[-1] - r["mm_energy"][-1]))
        weights.append(w_struct * factor_e)
        row_types.append("E")

    # ===== Build arrays & row-type balancing =====
    A = np.asarray(A, float); B = np.asarray(B, float); w = np.asarray(weights, float)
    row_types = np.asarray(row_types)

    sigma_E = MAD(B[row_types == "E"]); sigma_F = MAD(B[row_types == "F"]); sigma_H = MAD(B[row_types == "H"])
    lambda_E, lambda_F, lambda_H = 1.0, 1.0, 0.3  # tune if needed
    scale_vec = np.ones_like(B)
    if np.any(row_types == "E"): scale_vec[row_types == "E"] *= (lambda_E / sigma_E)
    if np.any(row_types == "F"): scale_vec[row_types == "F"] *= (lambda_F / sigma_F)
    if np.any(row_types == "H"): scale_vec[row_types == "H"] *= (lambda_H / sigma_H)
    w *= scale_vec  # scale weights, not A/B

    # ===== Column standardization & fit =====
    col_scale = np.maximum(np.linalg.norm(A, axis=0), 1e-12)
    A_scaled = A / col_scale[None, :]

    logger.info("Fitting FF parameters ...")
    #reg = ElasticNet(alpha=1e-5, l1_ratio=0.2, fit_intercept=False, max_iter=20000)
    reg = Lasso(alpha=1e-6,fit_intercept=False)
    reg.fit(A_scaled, B, sample_weight=w)
    fit = reg.coef_ / col_scale
    logger.info("Fit complete.")

    #atomids shape
    for term in mol.terms:
        if hasattr(term, "atomids"):
            arr = np.asarray(term.atomids)
            print(type(term), arr.shape, arr.dtype)
            break
    # write parameters back
    with mol.terms.add_ignore('charge_flux'):
        for term in mol.terms:
            if term.idx < len(fit):
                term.set_fitparameters(fit)

    # --- build full_md_hessian_1d exactly like the original (from the first good Hessian structure) ---
    if full_md_hessian_rows_ref is not None:
        full_md_hessian_rows_ref = np.asarray(full_md_hessian_rows_ref, float)   # (m(m+1)/2, nfit)
        full_md_hessian_1d = np.sum(full_md_hessian_rows_ref * fit, axis=1)      # fitted part only
        qm_vec_for_err = qm_hessian_ref                                          # same packed length
    else:
        # no valid Hessian structure was usable; fall back to zeros of the correct length
        m = 3 * mol.topo.n_atoms
        full_md_hessian_1d = np.zeros(m * (m + 1) // 2, float)
        qm_vec_for_err = full_md_hessian_1d  # error will print as zeros
        # quick diagnostics
        B_hat = A @ fit
        resid = B_hat - B
        for tag in ("E","F","H"):
            mask = (row_types == tag)
            if np.any(mask):
                r = resid[mask]
                mae = float(np.mean(np.abs(r))); rmse = float(np.sqrt(np.mean(r**2))); mx = float(np.max(np.abs(r)))
                logger.info(f"[{tag}] n={r.size}  MAE={mae:.4f}  RMSE={rmse:.4f}  Max|err|={mx:.4f}")

    err = full_md_hessian_1d-qm.hessian
    mae = np.abs(err).mean()
    rmse = (err**2).mean()**0.5
    max_err = np.max(np.abs(err))
    print('mae:', mae*0.2390057361376673)
    print('rmse:', rmse*0.2390057361376673)
    print('max_err:', max_err*0.2390057361376673)

    return full_md_hessian_1d


