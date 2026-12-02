#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
BSR topographic correction following Ohde et al. (2018)

Input ASCII columns:

X(m) Y(m) WaterDepth(m) BSRDepth(mbsf) SeafloorTemp(C)

Output:
    q/q0
    geothermal gradient
    BSR-derived heat flow
    topographically corrected heat flow
"""

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar


# ---------------------------------------------------------
# USER PARAMETERS
# ---------------------------------------------------------

THERMAL_CONDUCTIVITY = 1.0      # W/m/K
M_FOURIER = 80                  # as used by Ohde et al.
MAX_GRADIENT = 0.20             # °C/m (200 °C/km)
MIN_GRADIENT = 0.005            # °C/m (5 °C/km)


# ---------------------------------------------------------
# HYDRATE STABILITY
# ---------------------------------------------------------

def hydrate_temperature(pressure_mpa):
    """
    Approximate methane hydrate stability curve.

    Returns temperature in degC.

    For rigorous work replace with:
    Tishchenko et al. (2005)
    """

    return 1.0 + 0.018 * pressure_mpa


# ---------------------------------------------------------
# PRESSURE
# ---------------------------------------------------------

def hydrostatic_pressure(water_depth,
                         bsr_depth,
                         rho_w=1025.0,
                         rho_s=1800.0,
                         g=9.81):
    """
    Pressure at BSR (MPa)

    water_depth and bsr_depth in meters
    """

    pressure_pa = (
        rho_w * g * water_depth +
        rho_s * g * bsr_depth
    )

    return pressure_pa / 1e6


# ---------------------------------------------------------
# FOURIER TOPOGRAPHIC MODEL
# ---------------------------------------------------------

def compute_fourier_coefficients(x,
                                 bathy,
                                 M):

    L = 2.0 * (x.max() - x.min())

    x0 = x - x.min()

    A = np.zeros(M + 1)

    mean_depth = np.mean(bathy)

    relief = bathy - mean_depth

    for k in range(M + 1):

        cos_term = np.cos(
            2.0 * np.pi * k * x0 / L
        )

        A[k] = (
            2.0 / len(x)
        ) * np.sum(relief * cos_term)

    return A, L


def temperature_field(x,
                      z,
                      alpha,
                      A,
                      L):

    T = alpha * z

    M = len(A) - 1

    for k in range(M + 1):

        decay = np.exp(
            -2.0 * np.pi * k * z / L
        )

        cos_term = np.cos(
            2.0 * np.pi * k * x / L
        )

        T += A[k] * decay * cos_term

    return T


# ---------------------------------------------------------
# FIT REGIONAL GEOTHERMAL GRADIENT
# ---------------------------------------------------------

def fit_background_gradient(x,
                            bathy,
                            bsr_depth,
                            seafloor_temp):

    pressure = hydrostatic_pressure(
        bathy,
        bsr_depth
    )

    t_bsr = hydrate_temperature(
        pressure
    )

    A, L = compute_fourier_coefficients(
        x,
        bathy,
        M_FOURIER
    )

    def misfit(alpha):

        temps = []

        x0 = x - x.min()

        for xi, zi, tsf in zip(
                x0,
                bsr_depth,
                seafloor_temp):

            temp = tsf + temperature_field(
                np.array([xi]),
                np.array([zi]),
                alpha,
                A,
                L
            )[0]

            temps.append(temp)

        temps = np.asarray(temps)

        return np.mean(
            (temps - t_bsr) ** 2
        )

    result = minimize_scalar(
        misfit,
        bounds=(MIN_GRADIENT,
                MAX_GRADIENT),
        method="bounded"
    )

    return result.x, A, L


# ---------------------------------------------------------
# LOCAL HEAT FLOW AMPLIFICATION
# ---------------------------------------------------------

def compute_q_ratio(x,
                    bathy,
                    alpha,
                    A,
                    L):

    x0 = x - x.min()

    qratio = []

    eps = 1.0

    for xi in x0:

        t1 = temperature_field(
            np.array([xi]),
            np.array([0.0]),
            alpha,
            A,
            L
        )[0]

        t2 = temperature_field(
            np.array([xi]),
            np.array([eps]),
            alpha,
            A,
            L
        )[0]

        gradient_local = (
            t2 - t1
        ) / eps

        qratio.append(
            gradient_local / alpha
        )

    return np.asarray(qratio)


# ---------------------------------------------------------
# MAIN
# ---------------------------------------------------------

def main():

    infile = "bsr_profile.dat"

    df = pd.read_csv(
        infile,
        delim_whitespace=True,
        header=None,
        comment="#",
        names=[
            "X",
            "Y",
            "WaterDepth",
            "BSRDepth",
            "SeafloorTemp"
        ]
    )

    #
    # profile distance
    #
    dx = np.diff(df["X"])
    dy = np.diff(df["Y"])

    dist = np.concatenate(
        ([0],
         np.cumsum(
             np.sqrt(dx**2 + dy**2)
         ))
    )

    water_depth = df["WaterDepth"].values
    bsr_depth = df["BSRDepth"].values
    t0 = df["SeafloorTemp"].values

    #
    # fit geothermal gradient
    #
    alpha, A, L = fit_background_gradient(
        dist,
        water_depth,
        bsr_depth,
        t0
    )

    #
    # local amplification factor q/q0
    #
    qratio = compute_q_ratio(
        dist,
        water_depth,
        alpha,
        A,
        L
    )

    #
    # BSR temperature
    #
    pressure = hydrostatic_pressure(
        water_depth,
        bsr_depth
    )

    T_bsr = hydrate_temperature(
        pressure
    )

    #
    # geothermal gradient from BSR
    #
    grad_local = (
        T_bsr - t0
    ) / bsr_depth

    #
    # heat flow
    #
    hf_bsr = (
        grad_local *
        THERMAL_CONDUCTIVITY *
        1000.0
    )

    #
    # corrected heat flow
    #
    hf_corrected = hf_bsr / qratio

    out = pd.DataFrame({

        "X": df["X"],
        "Y": df["Y"],
        "WaterDepth_m": water_depth,
        "BSRDepth_mbsf": bsr_depth,
        "SeafloorTemp_C": t0,

        "q_q0": qratio,

        "HeatFlow_BSR_mWm2":
            hf_bsr,

        "HeatFlow_Corrected_mWm2":
            hf_corrected,

        "GeothermalGradient_C_per_km":
            grad_local * 1000.0

    })

    outfile = "BSR_topographic_correction.dat"

    out.to_csv(
        outfile,
        sep="\t",
        index=False,
        float_format="%.4f"
    )

    print()
    print("Best-fit regional gradient:")
    print(
        f"{alpha*1000:.2f} °C/km"
    )

    print()
    print("Output written to:")
    print(outfile)


if __name__ == "__main__":
    main()
