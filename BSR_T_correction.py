#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import time
import numpy as np
import pandas as pd
from pyproj import Geod
from scipy.optimize import minimize_scalar

# ----------------------------------------------------------
# Numerical-model parameters
# ----------------------------------------------------------

# Regular horizontal grid spacing in metres.
# Set to something close to the median original profile spacing.
DX_MODEL = 50 #50.0

# Vertical grid spacing in metres.
DZ_MODEL = 10 #10.0

# Additional model thickness below the deepest BSR.
BOTTOM_PADDING_M = 1500.0

# Trial range for the background geothermal gradient, in degC/km.
MIN_GRADIENT_CKM = 5.0
MAX_GRADIENT_CKM = 150.0

#Fourier-order parameter
FOURIER_MODES = 80

# ----------------------------------------------------------
# Read profile
# ----------------------------------------------------------

def read_profile(fname):
    
    cols = [
        "Longitude",
        "Latitude",
        "WaterDepth",
        "BSRDepth",
        "SeafloorTemp"
    ]

    df = pd.read_csv(
        fname,
        sep=r"\s+",
        comment="#",
        names=cols
    )

    if len(df) < 3:
        raise ValueError(
            "The input profile must contain at least three rows."
        )

    for column in cols:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    valid_coordinates = (
        np.isfinite(df["Longitude"])
        & np.isfinite(df["Latitude"])
    )

    if not np.all(valid_coordinates):
        raise ValueError(
            "Longitude and Latitude must be valid at every row."
        )

    if np.any(df["WaterDepth"] <= 0.0):
        print(
            "Warning: nonpositive water depths are present. "
            "They will not produce valid BSR temperatures."
        )

    return df

# ----------------------------------------------------------
# Distance along profile
# ----------------------------------------------------------

#def cumulative_distance(x, y):

#    dx = np.diff(x)
#    dy = np.diff(y)

#    ds = np.sqrt(dx**2 + dy**2)

#    return np.concatenate(([0.0], np.cumsum(ds)))

#
# profile distance from longitude/latitude
#

def cumulative_distance(lon, lat):

    geod = Geod(ellps="WGS84")

    segment_lengths = []

    for i in range(len(lon) - 1):

        _, _, dist_m = geod.inv(
            lon[i],
            lat[i],
            lon[i+1],
            lat[i+1]
        )

        segment_lengths.append(dist_m)

    return np.concatenate(
        ([0.0], np.cumsum(segment_lengths))
    )

# ----------------------------------------------------------
# BSR temperature
# ----------------------------------------------------------

def compute_bsr_temperature(wd, bsr):

    z = wd + bsr

    if z <= 0:
        return np.nan

    return 9.1256 * np.log(z) - 50.059

# ----------------------------------------------------------
# Regular profile interpolation
# ----------------------------------------------------------
def prepare_regular_profile(
        distance,
        water_depth,
        bsr_depth,
        seafloor_temp,
        dx_model):

    xmax = np.nanmax(distance)
    
    xmin = np.nanmin(distance)

    x_model = np.arange(
        xmin,
        xmax + dx_model,
        dx_model
    )

    wd_model = np.interp(
        x_model,
        distance,
        water_depth
    )

    bsr_model = interpolate_finite(
        x_model,
        distance,
        bsr_depth
    )

    tsf_model = np.interp(
        x_model,
        distance,
        seafloor_temp
    )

    return (
        x_model,
        wd_model,
        bsr_model,
        tsf_model
    )
    
# ----------------------------------------------------------
# Vertical grid construction
# ----------------------------------------------------------
def construct_vertical_grid(
        water_depth,
        bsr_depth,
        dz,
        bottom_padding):


    valid = (
        np.isfinite(water_depth)
        & np.isfinite(bsr_depth)
    )

    max_depth = np.nanmax(
        (water_depth + bsr_depth)[valid]
    )

    zmax = (
        max_depth +
        bottom_padding
    )

    return np.arange(
        0.0,
        zmax + dz,
        dz
    )
    
# ----------------------------------------------------------
# Interpolation helper
# ----------------------------------------------------------
def interpolate_finite(
        x_new,
        x,
        values):

    good = np.isfinite(values)

    if np.sum(good) < 2:
        return np.full(
            len(x_new),
            np.nan
        )

    return np.interp(
        x_new,
        x[good],
        values[good]
    )
    
# ----------------------------------------------------------
# Finite-difference thermal solver
# ----------------------------------------------------------
def solve_temperature_field(
        x,
        z,
        water_depth,
        seafloor_temp,
        alpha_ckm):

    alpha = alpha_ckm / 1000.0

    #
    # Ohde et al. (2018):
    # lambda = 2 * profile length
    #
    L = x.max() - x.min()
    lam = 2.0 * L

    M = min(
        FOURIER_MODES,
        max(5, len(x)//5)
    )

    #
    # Build matrix relating Ak
    # to the seafloor boundary constraint
    #
    G = np.zeros(
        (len(x), M + 1),
        dtype=float
    )

    for k in range(M + 1):

        G[:, k] = (
            np.exp(
                -2.0*np.pi*k*water_depth/lam
            )
            *
            np.cos(
                2.0*np.pi*k*x/lam
            )
        )

    rhs = (
        seafloor_temp
        -
        alpha*water_depth
    )

    #
    # Solve for Ak
    #
    A, *_ = np.linalg.lstsq(
        G,
        rhs,
        rcond=1e-10
    )
    
    cond = np.linalg.cond(G)
    
    if cond > 1e10:
        print(
            f"WARNING: ill-conditioned Fourier matrix "
            f"(cond={cond:.2e})"
        )

    print(
        f"Fourier matrix condition number = "
        f"{cond:.2e}"
    )

    #
    # Evaluate T(x,z)
    #
    nx = len(x)
    nz = len(z)

    X, Z = np.meshgrid(
        x,
        z
    )

    T = alpha * Z

    for k in range(M + 1):

        T += (
            A[k]
            *
            np.exp(
                -2.0*np.pi*k*Z/lam
            )
            *
            np.cos(
                2.0*np.pi*k*X/lam
            )
        )

    #
    # Mask ocean
    #
    surface_index = np.zeros(
        nx,
        dtype=int
    )

    for ix in range(nx):

        ktop = np.argmin(
            np.abs(
                z - water_depth[ix]
            )
        )

        surface_index[ix] = ktop

        T[:ktop, ix] = np.nan

    return (
        T,
        surface_index,
        A,
        lam
    )
    
    
# ----------------------------------------------------------
# Compute q/q0
# ----------------------------------------------------------
def compute_surface_qratio(
        x,
        water_depth,
        alpha_ckm,
        A,
        lam):

    alpha = alpha_ckm / 1000.0

    grad = np.full(
        len(x),
        alpha,
        dtype=float
    )

    for k in range(1, len(A)):

        grad -= (
            A[k]
            *
            (2.0*np.pi*k/lam)
            *
            np.exp(
                -2.0*np.pi*k*water_depth/lam
            )
            *
            np.cos(
                2.0*np.pi*k*x/lam
            )
        )

    qratio = grad / alpha

    gradient_ckm = grad * 1000.0

    return (
        qratio,
        gradient_ckm
    )
#--------------------------------
def evaluate_temperature(
        x0,
        z0,
        alpha_ckm,
        A,
        lam):

    alpha = alpha_ckm / 1000.0

    T = alpha * z0

    for k in range(len(A)):

        T += (
            A[k]
            * np.exp(
                -2.0*np.pi*k*z0/lam
            )
            * np.cos(
                2.0*np.pi*k*x0/lam
            )
        )

    return T

# ----------------------------------------------------------
# Background gradient fitting
# ----------------------------------------------------------
def fit_background_gradient(
        x,
        z,
        water_depth,
        bsr_depth,
        seafloor_temp,
        observed_bsr_temperature):

    valid = (
        np.isfinite(observed_bsr_temperature)
        & np.isfinite(bsr_depth)
        & (bsr_depth > 0)
    )

    def objective(alpha_ckm):

        (
            T,
            surface_index,
            A,
            lam
        ) = solve_temperature_field(
            x,
            z,
            water_depth,
            seafloor_temp,
            alpha_ckm
        )

        calculated = np.full(
            len(x),
            np.nan
        )

        for ix in range(len(x)):

            if not valid[ix]:
                continue

            depth = (
                water_depth[ix]
                + bsr_depth[ix]
            )

            calculated[ix] = evaluate_temperature(
                x[ix],
                depth,
                alpha_ckm,
                A,
                lam
            )

        residual = (
            calculated[valid]
            -
            observed_bsr_temperature[valid]
        )

        good = np.isfinite(residual)

        if np.sum(good) < 3:
            return 1e30

        return np.sqrt(
            np.mean(
                residual[good]**2
            )
        )

    result = minimize_scalar(
        objective,
        bounds=(
            MIN_GRADIENT_CKM,
            MAX_GRADIENT_CKM
        ),
        method="bounded"
    )

    alpha_best = result.x

    (
        T,
        surface_index,
        A,
        lam
    ) = solve_temperature_field(
        x,
        z,
        water_depth,
        seafloor_temp,
        alpha_best
    )

    calculated = np.full(
        len(x),
        np.nan
    )

    for ix in range(len(x)):

        if not valid[ix]:
            continue

        depth = (
            water_depth[ix]
            + bsr_depth[ix]
        )

        calculated[ix] = evaluate_temperature(
            x[ix],
            depth,
            alpha_best,
            A,
            lam
        )

    return (
        alpha_best,
        T,
        surface_index,
        A,
        lam,
        calculated
    )

# ----------------------------------------------------------
# Main
# ----------------------------------------------------------

def process_profile(input_file,
                    output_file):

    df = read_profile(input_file)

    distance = cumulative_distance(
        df["Longitude"].values,
        df["Latitude"].values
)

    spacing = np.diff(distance)

    print(
        "Mean spacing:",
        np.mean(spacing),
        "m"
    )

    df["Distance_m"] = distance

    total_depth = (
        df["WaterDepth"].to_numpy(dtype=float)
        + df["BSRDepth"].to_numpy(dtype=float)
    )

    valid_bsr = (
        np.isfinite(df["WaterDepth"].to_numpy(dtype=float))
        & np.isfinite(df["BSRDepth"].to_numpy(dtype=float))
        & np.isfinite(df["SeafloorTemp"].to_numpy(dtype=float))
        & (df["BSRDepth"].to_numpy(dtype=float) > 0.0)
        & (total_depth > 0.0)
    )

    df["BSRTemp_C"] = np.nan

    rows = df.loc[
        valid_bsr,
        ["WaterDepth", "BSRDepth"]
    ]

    df.loc[valid_bsr, "BSRTemp_C"] = [
        compute_bsr_temperature(wd, bsr)
        for wd, bsr in zip(
            rows["WaterDepth"],
            rows["BSRDepth"]
        )
    ]

    df["Gradient_raw_Ckm"] = np.nan

    df.loc[valid_bsr, "Gradient_raw_Ckm"] = (
        (
            df.loc[valid_bsr, "BSRTemp_C"]
            - df.loc[valid_bsr, "SeafloorTemp"]
        )
        / df.loc[valid_bsr, "BSRDepth"]
        * 1000.0
    )


    # ------------------------------------------------------
    # Resample profile onto a uniform model grid
    # ------------------------------------------------------

    (
        x_model,
        wd_model,
        bsr_model,
        tsf_model
    ) = prepare_regular_profile(
        distance=df["Distance_m"].to_numpy(),
        water_depth=df["WaterDepth"].to_numpy(),
        bsr_depth=df["BSRDepth"].to_numpy(),
        seafloor_temp=df["SeafloorTemp"].to_numpy(),
        dx_model=DX_MODEL
    )

    # Observed BSR equilibrium temperature on model grid.
    tbsr_model_observed = np.full(
        x_model.shape,
        np.nan,
        dtype=float
    )

    valid_model_bsr = (
        np.isfinite(bsr_model)
        & (bsr_model > 0.0)
        & np.isfinite(wd_model)
    )

    tbsr_model_observed[valid_model_bsr] = (
        9.1256
        * np.log(
            wd_model[valid_model_bsr]
            + bsr_model[valid_model_bsr]
        )
        - 50.059
    )

    # ------------------------------------------------------
    # Construct the vertical grid
    # ------------------------------------------------------

    z_model = construct_vertical_grid(
        water_depth=wd_model,
        bsr_depth=bsr_model,
        dz=DZ_MODEL,
        bottom_padding=BOTTOM_PADDING_M
    )

    print("")
    print("Thermal model grid")
    print(f"  Horizontal nodes: {len(x_model)}")
    print(f"  Vertical nodes:   {len(z_model)}")
    print(
        f"  Horizontal spacing: "
        f"{x_model[1] - x_model[0]:.2f} m"
    )
    
    print(
        f"  Vertical spacing: "
        f"{z_model[1] - z_model[0]:.2f} m"
    )
    
    print(
        f"  Maximum depth: "
        f"{z_model[-1]:.2f} m below sea level"
    )
    
    print("")

    # ------------------------------------------------------
    # Fit background gradient and solve thermal model
    # ------------------------------------------------------

    (
        alpha_best_ckm,
        temperature_model,
        surface_index,
        fourier_A,
        fourier_lambda,
        tbsr_model_calculated,
    ) = fit_background_gradient(
        x=x_model,
        z=z_model,
        water_depth=wd_model,
        bsr_depth=bsr_model,
        seafloor_temp=tsf_model,
        observed_bsr_temperature=tbsr_model_observed
    )

    # ------------------------------------------------------
    # Calculate topographic amplification q/q0
    # ------------------------------------------------------

    (
        qratio_model,
        surface_gradient_model
    ) = compute_surface_qratio(
        x=x_model,
        water_depth=wd_model,
        alpha_ckm=alpha_best_ckm,
        A=fourier_A,
        lam=fourier_lambda
    )

    # Do not clip q/q0 silently. Flag nonphysical values.
    invalid_qratio = (
        ~np.isfinite(qratio_model)
        | (qratio_model <= 0.0)
    )

    qratio_model[invalid_qratio] = np.nan

    # ------------------------------------------------------
    # Interpolate model results back to original samples
    # ------------------------------------------------------

    df["q_q0"] = interpolate_finite(
        x_new=df["Distance_m"].to_numpy(),
        x=x_model,
        values=qratio_model
    )

    df["Model_surface_gradient_Ckm"] = (
        interpolate_finite(
            x_new=df["Distance_m"].to_numpy(),
            x=x_model,
            values=surface_gradient_model
        )
    )

    df["BSRTemp_model_C"] = interpolate_finite(
        x_new=df["Distance_m"].to_numpy(),
        x=x_model,
        values=tbsr_model_calculated
    )

    valid_correction = (
        np.isfinite(df["Gradient_raw_Ckm"])
        & np.isfinite(df["q_q0"])
        & (df["q_q0"] > 0.0)
    )

    df["Gradient_corrected_Ckm"] = np.nan

    df.loc[
        valid_correction,
        "Gradient_corrected_Ckm"
    ] = (
        df.loc[
            valid_correction,
            "Gradient_raw_Ckm"
        ]
        / df.loc[
            valid_correction,
            "q_q0"
        ]
    )

    print("")
    print(
        f"Best background gradient: "
        f"{alpha_best_ckm:.3f} degC/km"
    )
    print(
        f"Minimum q/q0: "
        f"{np.nanmin(qratio_model):.4f}"
    )
    print(
        f"Maximum q/q0: "
        f"{np.nanmax(qratio_model):.4f}"
    )    

    outcols = [
        "Distance_m",
        "Longitude",
        "Latitude",
        "WaterDepth",
        "BSRDepth",
        "SeafloorTemp",
        "BSRTemp_C",
        "BSRTemp_model_C",
        "Gradient_raw_Ckm",
        "Model_surface_gradient_Ckm",
        "q_q0",
        "Gradient_corrected_Ckm"
    ]


    df[outcols].to_csv(
        output_file,
        sep="\t",
        index=False,
        float_format="%.4f",
        na_rep="NaN"
    )

    print("")
    print("Profile processed successfully")
    print(f"Output written to: {output_file}")

if __name__ == "__main__":

    process_profile(
       "all_SIFL10.dat", #"ohde.dat", #"flat_test.dat", #"all_SIFL09.dat", 
       "all_SIFL10_corrected.dat" #"ohde_corrected.dat" #"flat_test9_corrected.dat"  #"all_SIFL09_corrected.dat" 
    )
