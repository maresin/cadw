import numpy as np
import pytest

def test_native_implementations_match_scipy_reference():
    scipy_stats = pytest.importorskip("scipy.stats")
    scipy_special = pytest.importorskip("scipy.special")
    scipy_opt = pytest.importorskip("scipy.optimize")
    scipy_interp = pytest.importorskip("scipy.interpolate")
    scipy_hier = pytest.importorskip("scipy.cluster.hierarchy")

    from cadw.ml.agglomerative import AgglomerativeClustering
    from cadw.ml.consensus_clustering import linear_sum_assignment
    from cadw.ml.lda import _digamma
    from cadw.ops.optim import minimize_lbfgs
    from cadw.ops.stats import chi2_categorical, chi2_sf, ks_2samp, mann_whitney_u, norm_cdf, norm_ppf, t_sf, welch_ttest
    from cadw.prep.imputers import TimeSeriesImputer

    rng = np.random.default_rng(42)

    # 1. Distributions & 2-sample tests vs scipy.stats
    xs = np.array([-2.5, -1.0, 0.0, 1.25, 2.75])
    for x in xs:
        assert abs(norm_cdf(x) - float(scipy_stats.norm.cdf(x))) < 1e-12
    for p in (0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99):
        assert abs(norm_ppf(p) - float(scipy_stats.norm.ppf(p))) < 1e-7

    assert abs(chi2_sf(7.8147, 3) - float(scipy_stats.chi2.sf(7.8147, 3))) < 1e-10
    assert abs(t_sf(2.1318, 15) - float(scipy_stats.t.sf(2.1318, 15)) * 2.0) < 1e-10

    a = rng.normal(0.0, 1.0, size=120)
    b = rng.normal(0.6, 1.2, size=110)
    d_nat, p_nat = ks_2samp(a, b)
    d_sp, p_sp = scipy_stats.ks_2samp(a, b, method="asymp")
    assert abs(d_nat - float(d_sp)) < 1e-12
    assert abs(p_nat - float(p_sp)) < 5e-6

    t_nat, pt_nat = welch_ttest(a, b)
    t_sp, pt_sp = scipy_stats.ttest_ind(a, b, equal_var=False)
    assert abs(t_nat - float(t_sp)) < 1e-10
    assert abs(pt_nat - float(pt_sp)) < 1e-10

    u_nat, pu_nat = mann_whitney_u(a, b)
    u_sp, pu_sp = scipy_stats.mannwhitneyu(a, b, alternative="two-sided")
    assert abs(u_nat - float(u_sp)) < 1e-10
    assert abs(pu_nat - float(pu_sp)) < 1e-5

    c_a = ["x"] * 40 + ["y"] * 60
    c_b = ["x"] * 20 + ["y"] * 80
    c_nat, pc_nat = chi2_categorical(c_a, c_b)
    c_sp, pc_sp, _, _ = scipy_stats.chi2_contingency([[40, 60], [20, 80]], correction=False)
    assert abs(c_nat - float(c_sp)) < 1e-10
    assert abs(pc_nat - float(pc_sp)) < 1e-10

    # 2. Digamma vs scipy.special.digamma
    pts = np.array([0.25, 0.5, 1.0, 2.5, 10.0])
    np.testing.assert_allclose(_digamma(pts), scipy_special.digamma(pts), rtol=1e-8, atol=1e-8)

    # 3. Hungarian linear_sum_assignment vs scipy.optimize.linear_sum_assignment
    cost = rng.uniform(0.0, 10.0, size=(7, 9))
    r_n, c_n = linear_sum_assignment(cost)
    r_s, c_s = scipy_opt.linear_sum_assignment(cost)
    assert abs(cost[r_n, c_n].sum() - cost[r_s, c_s].sum()) < 1e-12

    # 4. L-BFGS optimizer vs scipy.optimize.minimize
    A_q = np.diag([1.0, 3.0, 7.0, 12.0])
    b_q = np.array([2.0, -4.0, 1.5, 8.0])
    fg = lambda x: (0.5 * float(x @ A_q @ x) - float(b_q @ x), A_q @ x - b_q)
    x_nat, f_nat, _, ok = minimize_lbfgs(fg, np.zeros(4), tol=1e-9)
    res_sp = scipy_opt.minimize(fg, np.zeros(4), jac=True, method="L-BFGS-B", options={"ftol": 1e-12, "gtol": 1e-12})
    assert ok and np.allclose(x_nat, res_sp.x, atol=1e-6)

    # 5. CubicSpline & PCHIP vs scipy.interpolate
    x_v = np.array([0.0, 1.0, 2.5, 4.0, 6.0])
    y_v = np.sin(x_v) + 1.5
    arr = np.array([y_v[0], np.nan, y_v[1], np.nan, y_v[2], y_v[3], np.nan, y_v[4]])
    t_ax = np.array([0.0, 0.5, 1.0, 1.8, 2.5, 4.0, 5.0, 6.0])
    imp_cub = TimeSeriesImputer(time_col="t", method="cubic")
    out_cub = imp_cub._fill_1d_series(arr, 0.0, t_axis=t_ax)
    ref_cub = scipy_interp.CubicSpline(x_v, y_v, extrapolate=False)(t_ax)
    np.testing.assert_allclose(out_cub, ref_cub, atol=1e-10)

    imp_pch = TimeSeriesImputer(time_col="t", method="pchip")
    out_pch = imp_pch._fill_1d_series(arr, 0.0, t_axis=t_ax)
    ref_pch = scipy_interp.PchipInterpolator(x_v, y_v, extrapolate=False)(t_ax)
    np.testing.assert_allclose(out_pch, ref_pch, atol=1e-10)

    # 6. Ward hierarchical clustering vs scipy.cluster.hierarchy
    X_cl = np.vstack([rng.normal(-3.0, 0.3, size=(12, 2)), rng.normal(3.0, 0.3, size=(12, 2))])
    from cadw import CadwDataFrame
    import pyarrow as pa
    df_cl = CadwDataFrame.from_table(pa.table({"x0": pa.array(X_cl[:, 0]), "x1": pa.array(X_cl[:, 1])}))
    agg = AgglomerativeClustering(n_clusters=2, linkage="ward").fit(df_cl)
    Z_sp = scipy_hier.linkage(X_cl, method="ward")
    lbl_sp = scipy_hier.fcluster(Z_sp, t=2, criterion="maxclust") - 1
    assert agg._labels is not None
    # Same partition up to label permutation
    assert len(set(zip(agg._labels.tolist(), lbl_sp.tolist()))) == 2

def test_native_lp_qp_and_nelder_mead_match_scipy_reference():
    scipy_opt = pytest.importorskip("scipy.optimize")
    from cadw.ops.optim import minimize_nelder_mead, solve_lp_simplex, solve_qp_admm

    # 1. Two-phase simplex LP vs HiGHS linprog
    c = np.array([3.0, 5.0, 2.0, 4.0])
    A_ub = np.array([[2.0, 1.0, 1.0, 3.0], [1.0, 3.0, 2.0, 1.0]])
    b_ub = np.array([14.0, 15.0])
    A_eq = np.array([[1.0, 1.0, 1.0, 1.0]])
    b_eq = np.array([6.0])
    lo = np.array([0.0, 0.5, 0.0, 0.0])
    hi = np.array([4.0, 4.0, 3.0, 3.0])

    x_lp, val_lp, ok_lp, _ = solve_lp_simplex(c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, lower=lo, upper=hi, maximize=True)
    res_hi = scipy_opt.linprog(-c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=list(zip(lo, hi)), method="highs")
    assert ok_lp and res_hi.success
    assert abs(val_lp - (-float(res_hi.fun))) < 1e-8

    # 2. ADMM QP vs SLSQP
    Q = np.array([[2.0, 0.4, 0.0], [0.4, 1.5, 0.2], [0.0, 0.2, 1.0]])
    c_q = np.array([-3.0, -4.0, -2.0])
    Au_q = np.array([[1.0, 2.0, 1.0]])
    bu_q = np.array([3.5])
    Ae_q = np.array([[1.0, 1.0, 1.0]])
    be_q = np.array([2.0])
    lo_q = np.zeros(3)
    hi_q = np.array([1.5, 1.5, 1.5])

    x_qp, val_qp, ok_qp, _ = solve_qp_admm(c_q, Q_mat=Q, A_ub=Au_q, b_ub=bu_q, A_eq=Ae_q, b_eq=be_q, lower=lo_q, upper=hi_q, maximize=False, max_iter=1500, tol=1e-7)
    res_sqp = scipy_opt.minimize(
        lambda x: 0.5 * float(x @ Q @ x) + float(c_q @ x),
        x0=np.array([0.6, 0.7, 0.7]),
        jac=lambda x: Q @ x + c_q,
        bounds=list(zip(lo_q, hi_q)),
        constraints=[
            {"type": "ineq", "fun": lambda x: bu_q - Au_q @ x, "jac": lambda x: -Au_q},
            {"type": "eq", "fun": lambda x: Ae_q @ x - be_q, "jac": lambda x: Ae_q},
        ],
        method="SLSQP",
        options={"ftol": 1e-10},
    )
    assert ok_qp and res_sqp.success
    assert abs(val_qp - float(res_sqp.fun)) < 1e-5
    np.testing.assert_allclose(x_qp, res_sqp.x, atol=1e-3)

    # 3. Nelder-Mead vs scipy.optimize.minimize(..., method="Nelder-Mead")
    rosen = lambda x: (1.0 - x[0]) ** 2 + 100.0 * (x[1] - x[0] ** 2) ** 2
    x_nm, f_nm, _ = minimize_nelder_mead(rosen, np.array([-1.2, 1.0]), max_iter=1000, tol=1e-7)
    res_nm = scipy_opt.minimize(rosen, np.array([-1.2, 1.0]), method="Nelder-Mead", options={"xatol": 1e-7, "fatol": 1e-7, "maxiter": 1000})
    assert abs(f_nm - float(res_nm.fun)) < 1e-5
