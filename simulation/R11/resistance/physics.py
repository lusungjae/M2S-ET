"""Standalone two-source forward model with prescribed vapour resistances.

Equations: ts_pinn_synthetic/generator/numpy_physics.py and
experiments/identifiability_20261211/run_pilot.py. Recovery follows
conditional_inversion_20261211/numerical/recover_roots.py. The root and
acceptance tests match stage 8. No observed radiometric temperature is used.
"""
import math

import numpy as np
from scipy.optimize import least_squares


LOW = np.array([-4., -4., -4., -15., .02])
HIGH = np.array([6., 8., 6., 5., 5.])
TOLERANCE = 2e-12
MAX_RESIDUAL = 1e-7


def psi_h(z):
    if z >= 0:
        return -6.1 * math.log(z + (1 + z**2.5)**(1/2.5))
    return ((1-.057)/.78) * math.log((.33 + (-z)**.78)/.33)


def psi_m(z):
    if z >= 0:
        return -6.1 * math.log(z + (1 + z**2.5)**(1/2.5))
    y = -z
    x = (y/.33)**.333333
    limited_y = min(y, .41**-3)
    zero = -math.log(.33) + math.sqrt(3)*.41*.33**.333333*math.pi/6
    return (math.log(.33+limited_y)-3*.41*limited_y**.333333
            +.41*.33**.333333/2*math.log((1+x)**2/(1-x+x*x))
            +math.sqrt(3)*.41*.33**.333333*math.atan((2*x-1)/math.sqrt(3))+zero)


def saturation_pressure_pa(temperature_k):
    tc = temperature_k - 273.15
    return 610.78 * np.exp(17.2694*tc/(tc+237.3))


def transport(tc, ts, tac, zeta, c):
    height = c['z_u']-c['d_0']
    inv_l = zeta/height
    mom0 = psi_m(c['z_0M']*inv_l)
    denominator = math.log(height/c['z_0M'])-psi_m(zeta)+mom0
    if denominator <= 0:
        raise ValueError('Nonpositive momentum denominator')
    ustar = max(c['u']*c['KARMAN']/denominator,c['U_FRICTION_MIN'])
    ra = max((math.log((c['z_T']-c['d_0'])/c['z_0H'])
        -psi_h((c['z_T']-c['d_0'])*inv_l)+psi_h(c['z_0H']*inv_l))
        /(ustar*c['KARMAN']),c['R_A_MIN'])
    uc = max(ustar*(math.log((c['h_C']-c['d_0'])/c['z_0M'])
        -psi_m((c['h_C']-c['d_0'])*inv_l)+mom0)/c['KARMAN'],c['U_C_MIN'])
    ud = max(uc*c['wind_attenuation_canopy'],c['U_C_MIN'])
    us = max(uc*c['wind_attenuation_soil'],c['U_S_MIN'])
    rx = max(c['KN_C_dash']/c['LAI']*math.sqrt(c['leaf_width']/ud),c['RES_MIN'])
    rs = max(1/(c['KN_c']*max(ts-tac,0)**(1/3)+c['KN_b']*us),c['RES_MIN'])
    lc = c['emis_C']*c['SB']*tc**4
    ls = c['emis_S']*c['SB']*ts**4
    ln_s = c['emis_S']*c['taudl']*c['L_dn']+c['emis_S']*(1-c['taudl'])*lc-ls
    ln_c = (1-c['albl'])*(1-c['taudl'])*(c['L_dn']+ls)-2*(1-c['taudl'])*lc
    rn_c, rn_s = c['Sn_C']+ln_c,c['Sn_S']+ln_s
    return dict(R_A=ra,R_x=rx,R_S=rs,u_friction=ustar,Rn_C=rn_c,Rn_S=rn_s,
        G=c['g_ratio']*rn_s,H_C=c['c_air']*(tc-tac)/rx,
        H_S=c['c_air']*(ts-tac)/rs,
        H_air=c['c_air']*(tac-c['T_A_K'])/ra)


def state(x, c, met, rc, rs):
    """Evaluate the five normalized residuals and physical state.

    rc and rs are canopy and soil water-vapour resistances in s/m. The
    boundary layer resistances R_x and R_S also affect sensible heat.
    """
    tc, ts, tac = c["T_A_K"] + 10 * np.asarray(x[:3])
    zeta, eac = float(x[3]), 2000 * float(x[4])
    p = transport(tc, ts, tac, zeta, c)
    gamma = c["c_p"] * met["pressure_pa"] / (.622 * c["latent_heat"])
    k = c["c_air"] / gamma
    lec = k * (saturation_pressure_pa(tc) - eac) / (rc + p["R_x"])
    les = k * (saturation_pressure_pa(ts) - eac) / (rs + p["R_S"])
    leair = k * (eac - 1000 * met["actual_vapor_pressure_kpa"]) / p["R_A"]
    h, le = p["H_C"] + p["H_S"], lec + les
    hv = h + .61 * c["T_A_K"] * c["c_p"] * le / c["latent_heat"]
    target = (-(c["z_u"] - c["d_0"]) * c["KARMAN"] * c["GRAVITY"] / c["T_A_K"]
              * hv / (c["c_air"] * p["u_friction"]**3))
    residual = np.array([(p["Rn_C"] - p["H_C"] - lec) / 200,
                         (p["Rn_S"] - p["G"] - p["H_S"] - les) / 200,
                         (h - p["H_air"]) / 200, (le - leair) / 200, zeta - target])
    p.update(T_C=tc, T_S=ts, T_AC=tac, zeta=zeta, e_ac_pa=eac, H=h, LE=le,
             LE_C=lec, LE_S=les, T_R=(c["f_theta"]*tc**4 + (1-c["f_theta"])*ts**4)**.25,
             stomatal_resistance=rc, soil_vapour_resistance=rs)
    return residual, p


def _quality(p, norm, bound):
    if not math.isfinite(norm) or not all(map(math.isfinite, p.values())):
        return "NONFINITE"
    if norm > MAX_RESIDUAL:
        return "ROOT_RESIDUAL"
    if min(p["LE_C"], p["LE_S"]) < 0:
        return "CONDENSATION"
    temperatures = (p["T_C"], p["T_S"], p["T_AC"])
    if min(temperatures) < 250 or max(temperatures) > 360:
        return "TEMPERATURE_SCOPE"
    return "ACTIVE_BOUND" if bound else "PASS"


def _native(y):
    """Recover scaled soil temperature from q = cuberoot(T_S - T_AC)."""
    x = y.copy()
    x[1] = y[2] + y[1] ** 3 / 10.
    return x


def _recover(c, met, rc, rs, p):
    """Retry a large residual only. Keep the branch and limits of stage 8."""
    gamma = c["c_p"] * met["pressure_pa"] / (.622 * c["latent_heat"])
    ea = (1000 * met["actual_vapor_pressure_kpa"]
          + p["R_A"] * p["LE"] / (c["c_air"] / gamma))
    start = np.array([(p["T_C"] - c["T_A_K"]) / 10., .1,
                      (p["T_AC"] - c["T_A_K"]) / 10., p["zeta"], ea / 2000.])
    lower = np.array([-4., -5., -4., -15., .02])
    upper = np.array([6., 5., 6., 5., 5.])
    start = np.clip(start, lower + 1e-8, upper - 1e-8)
    best = None
    for attempts, q in enumerate((.1, -.1, 1.), 1):
        start[1] = q
        try:
            fit = least_squares(lambda y: state(_native(y), c, met, rc, rs)[0],
                                start, jac="3-point", bounds=(lower, upper),
                                ftol=TOLERANCE, xtol=TOLERANCE, gtol=TOLERANCE,
                                max_nfev=300)
            x = _native(fit.x)
            residual, physical = state(x, c, met, rc, rs)
            norm = float(np.max(np.abs(residual)))
            status = _quality(physical, norm, np.any(x <= LOW) or np.any(x >= HIGH))
            if best is None or norm < best[2]:
                best = (physical, status, norm, int(fit.nfev))
            if status == "PASS":
                break
        except (ArithmeticError, ValueError, np.linalg.LinAlgError):
            continue
    if best is None:
        best = (p, "FALLBACK_EXCEPTION", math.nan, 0)
    return (*best, attempts)


def solve(context, met, rc, rs):
    """Return (state, status, max_scaled_residual, nfev, fallback_attempts).

    Input uses stage-8 context and meteorology without Tr_K. rc and rs are
    positive water-vapour resistances in s/m. Only PASS states may be used
    in inference. nfev follows stage 8 (initial fit plus retained retry).
    """
    c = context
    if not (math.isfinite(rc) and rc > 0 and math.isfinite(rs) and rs > 0):
        return {}, "RESISTANCE_DOMAIN", math.nan, 0, 0
    try:
        start = np.array([.2, .6, .1, -.2,
                          (1000 * met["actual_vapor_pressure_kpa"]
                           + saturation_pressure_pa(c["T_A_K"])) / 4000])
        fit = least_squares(lambda x: state(x, c, met, rc, rs)[0], start,
                            jac="3-point", bounds=(LOW, HIGH), ftol=TOLERANCE,
                            xtol=TOLERANCE, gtol=TOLERANCE, max_nfev=180)
        residual, p = state(fit.x, c, met, rc, rs)
        norm = float(np.max(np.abs(residual)))
        status = _quality(p, norm, np.any(fit.active_mask))
        nfev = int(fit.nfev)
        if status == "ROOT_RESIDUAL":
            p, status, norm, extra, attempts = _recover(c, met, rc, rs, p)
            return p, status, norm, nfev + extra, attempts
        return p, status, norm, nfev, 0
    except (ArithmeticError, ValueError, np.linalg.LinAlgError) as exc:
        return {}, type(exc).__name__, math.nan, 0, 0
