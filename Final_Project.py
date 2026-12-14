"""
Modeling Forest Carbon Recovery Following Drought

Units:
    Carbon storage: kg C m^-2
    Carbon fluxes: kg C m^-2 yr^-1
    Time: years
    Turnover rates: yr^-1
"""

from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt


# ============================================================
# Model parameters and general settings
# ============================================================

# Create an output directory for all figures.
OUT = Path("drought_results")
OUT.mkdir(exist_ok=True)

# Baseline model parameters
P0 = 0.60          # Baseline net primary production (NPP)
KV = 0.20          # Vegetation turnover rate
KS = 0.05          # Soil decomposition rate

# Drought and simulation parameters
START = 5.0        # Year when drought begins
DURATION = 3.0     # Reference drought duration
REDUCTION = 0.50   # Fraction of NPP lost during drought
FOLLOW = 200.0     # Years simulated after drought ends
DT = 0.01          # Time step for Questions 2-4

# Consistent plotting settings
NAMES = ("Vegetation", "Soil", "Total")
COLORS = ("#00856a", "#cb4b00", "#2166ac")
STYLES = ("-", "--", "-.")


def save_plot(fig, name):
    """
    Save a high-resolution figure in the output directory.
    """

    fig.savefig(
        OUT / name,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )


# ============================================================
# Question 1. Model Development and Validation
# ============================================================

def simulate(reduction=REDUCTION, duration=DURATION,
             ks=KS, dt=DT, method="backward"):
    """
    Simulate vegetation and soil carbon storage using either
    Forward Euler or Backward Euler.

    Parameters
    ----------
    reduction : float
        Fractional reduction in NPP during drought.
    duration : float
        Drought duration in years.
    ks : float
        Soil decomposition rate.
    dt : float
        Numerical time step in years.
    method : str
        Either "forward" or "backward".

    Returns
    -------
    t : array
        Simulation time.
    P : array
        NPP applied over each time interval.
    X : array
        Vegetation, soil, and total carbon storage.
    end : int
        Index corresponding to the end of drought.
    """

    # Check the numerical method and model parameters.
    if method not in ("forward", "backward"):
        raise ValueError("Choose forward or backward.")

    if not 0 <= reduction <= 1 or min(ks, duration, dt) <= 0:
        raise ValueError(
            "Check NPP reduction, duration, rate and time step."
        )

    # Align the beginning and end of drought with time steps.
    steps = np.array([START, duration, FOLLOW]) / dt

    if not np.allclose(steps, np.rint(steps),
                       rtol=0, atol=1e-8):
        raise ValueError(
            "Choose a time step that divides all three intervals."
        )

    first, length, follow = np.rint(steps).astype(int)

    end = first + length
    n = end + follow

    # Construct the simulation time array.
    t = np.arange(n + 1) * dt

    # Construct the NPP forcing.
    # P[i] applies over the interval from t[i] to t[i+1].
    P = np.full(n, P0)

    # Reduce NPP during drought and restore it afterward.
    P[first:end] *= 1 - reduction

    # Allocate arrays for vegetation and soil carbon.
    V = np.empty(n + 1)
    S = np.empty(n + 1)

    # Initialize both carbon pools at equilibrium.
    # At equilibrium, dV/dt = 0 and dS/dt = 0.
    V[0] = P0 / KV
    S[0] = P0 / ks

    # Integrate the governing equations through time.
    for i, p in enumerate(P):

        if method == "forward":

            # Forward Euler evaluates fluxes using the
            # carbon stocks at the current time step.
            litter = KV * V[i]

            V[i+1] = V[i] + dt * (p - litter)

            S[i+1] = S[i] + dt * (
                litter - ks * S[i]
            )

        else:

            # Backward Euler evaluates fluxes using the
            # updated carbon stocks.

            # Solve the vegetation equation first.
            V[i+1] = (
                V[i] + dt * p
            ) / (1 + dt * KV)

            # Use updated vegetation carbon to solve
            # the soil carbon equation.
            S[i+1] = (
                S[i] + dt * KV * V[i+1]
            ) / (1 + dt * ks)

    # Calculate total ecosystem carbon storage.
    C = V + S

    # Store all three carbon stocks in one array.
    X = np.column_stack((V, S, C))

    return t, P, X, end


def analytical(t, P, ks=KS):
    """
    Calculate the analytical solutions for vegetation
    and soil carbon under piecewise-constant NPP.

    The analytical solution is evaluated separately before,
    during, and after drought. The final carbon stocks from
    each interval provide the initial conditions for the
    following interval.
    """

    V = np.empty_like(t)
    S = np.empty_like(t)

    # Initial equilibrium conditions
    V[0] = P0 / KV
    S[0] = P0 / ks

    # Identify the time indices where NPP changes.
    edges = np.r_[
        0,
        np.flatnonzero(np.diff(P)) + 1,
        len(P)
    ]

    # Evaluate each constant-NPP interval.
    for left, right in zip(edges[:-1], edges[1:]):

        segment = slice(left, right + 1)

        # Time elapsed since the beginning of this interval.
        tau = t[segment] - t[left]

        p = P[left]

        # Differences between the initial stocks and
        # the equilibrium associated with the current NPP.
        A = V[left] - p / KV
        B = S[left] - p / ks

        # Exponential decay terms
        ev = np.exp(-KV * tau)
        es = np.exp(-ks * tau)

        # Calculate the vegetation-to-soil transfer term.
        # Treat equal turnover rates separately to avoid
        # division by zero.
        if ks == KV:
            transfer = tau * ev
        else:
            transfer = (ev - es) / (ks - KV)

        # Analytical vegetation carbon solution
        V[segment] = p / KV + A * ev

        # Analytical soil carbon solution
        S[segment] = (
            p / ks
            + B * es
            + KV * A * transfer
        )

    return np.column_stack((V, S))


def validate():
    """
    Validate both numerical methods against the analytical
    solutions, estimate convergence order, and verify the
    total ecosystem carbon budget.
    """

    # Time steps specified in the laboratory assignment.
    steps = np.array([
        0.5, 0.25, 0.125, 0.0625, 0.01, 0.005
    ])

    fig, axes = plt.subplots(
        1, 2,
        figsize=(10, 4),
        layout="constrained"
    )

    max_residual = 0.0

    # Calculate equilibrium carbon stocks.
    v0 = P0 / KV
    s0 = P0 / KS

    print("\nQuestion 1. Model Development and Validation")
    print(f"Vegetation equilibrium = {v0:.2f} kg C m^-2")
    print(f"Soil equilibrium = {s0:.2f} kg C m^-2")
    print(f"Total equilibrium = {v0+s0:.2f} kg C m^-2")

    # Test both Euler methods.
    for method, style in [
        ("forward", "o-"),
        ("backward", "s--")
    ]:

        errors = []

        for dt in steps:

            # Run the numerical drought simulation.
            t, P, X, _ = simulate(
                dt=dt,
                method=method
            )

            # Run a corresponding control simulation.
            _, _, ctrl, _ = simulate(
                reduction=0,
                dt=dt,
                method=method
            )

            # Confirm that the control remains at equilibrium.
            np.testing.assert_allclose(
                ctrl - ctrl[0],
                0,
                atol=1e-10
            )

            # Calculate the analytical solution.
            exact = analytical(t, P)

            # Calculate maximum absolute numerical errors
            # for vegetation and soil over the entire simulation.
            error = np.max(
                np.abs(X[:, :2] - exact),
                axis=0
            )

            errors.append(error)

            # Verify the total carbon budget.
            # Adding both governing equations gives
            # dC/dt = P - ks*S.
            #
            # The vegetation-to-soil transfer cancels because
            # it is internal to the ecosystem.
            if method == "forward":
                soil = X[:-1, 1]
            else:
                soil = X[1:, 1]

            residual = (
                np.diff(X[:, 2])
                - dt * (P - KS * soil)
            )

            max_residual = max(
                max_residual,
                np.max(np.abs(residual))
            )

        errors = np.array(errors)

        # Estimate convergence order from successive time steps.
        # Use the actual time-step ratios because the specified
        # time steps are not uniformly spaced.
        orders = (
            np.diff(np.log(errors), axis=0)
            / np.diff(np.log(steps))[:, None]
        )

        # Print validation results.
        print(f"\n{method.title()} Euler")
        print("dt        V error     S error")

        for dt, (ev, es) in zip(steps, errors):
            print(f"{dt:7.4f}  {ev:.7f}  {es:.7f}")

        print(
            "Convergence order (V, S):",
            orders[-1].round(4)
        )

        # Plot maximum absolute errors on logarithmic axes.
        for j, ax in enumerate(axes):

            ax.loglog(
                steps,
                errors[:, j],
                style,
                mfc="none",
                label=method.title() + " Euler"
            )

    print(
        f"\nMaximum carbon budget residual: "
        f"{max_residual:.2e} kg C m^-2"
    )

    # Add a first-order reference slope to both panels.
    for ax, name in zip(axes, NAMES):

        ax.loglog(
            steps,
            0.02 * steps,
            "k:",
            label="First-order slope"
        )

        ax.set_title(name)
        ax.set_xlabel("Time step (yr)")
        ax.set_ylabel("Max. error (kg C m$^{-2}$)")
        ax.grid(alpha=0.25)

    axes[0].legend(frameon=False)

    save_plot(fig, "01_convergence.png")


# ============================================================
# Question 2. Ecosystem Recovery Following Drought
# ============================================================

def experiment(reduction=REDUCTION,
               duration=DURATION,
               ks=KS):
    """
    Run a drought simulation and its corresponding control
    using Backward Euler.

    Calculate absolute and percentage carbon deficits
    relative to the control simulation.
    """

    # Run the drought experiment.
    t, P, X, end = simulate(
        reduction,
        duration,
        ks
    )

    # Run the control using identical model parameters
    # without reducing NPP.
    _, _, control, _ = simulate(
        0.0,
        duration,
        ks
    )

    # Verify that the control remains at equilibrium.
    np.testing.assert_allclose(
        control - control[0],
        0,
        atol=1e-10
    )

    # Absolute carbon deficit
    deficit = control - X

    # Percentage carbon deficit
    percent = 100 * deficit / control

    # Express time relative to the end of drought.
    # Negative values indicate time before drought ends.
    years = t - t[end]

    return years, P, X, end, deficit, percent


def recovery(percent, end, threshold=1.0):
    """
    Calculate the time required for a carbon stock to return
    to within the specified percentage of its control value
    and remain within that range.

    Return zero if the stock never exceeds the threshold.
    Return NaN if recovery is not achieved by the end of
    the simulation.
    """

    # Identify all time steps outside the recovery threshold
    # following the end of drought.
    outside = np.flatnonzero(
        np.abs(percent[end:]) > threshold
    )

    # The carbon stock is already within the threshold
    # and remains within it.
    if outside.size == 0:
        return 0.0

    # The carbon stock has not recovered by the final time.
    if outside[-1] == len(percent) - end - 1:
        return np.nan

    # Use the first time step after the final threshold
    # violation to identify sustained recovery.
    #
    # This is important for soil carbon because soil carbon
    # may continue decreasing after drought ends.
    return (outside[-1] + 1) * DT


def baseline():
    """
    Calculate carbon deficits, maximum carbon losses,
    recovery times, and soil carbon fluxes for the
    reference three-year drought.
    """

    years, P, X, end, deficit, pct = experiment()

    # Calculate vegetation-to-soil carbon transfer.
    litter = KV * X[:, 0]

    # Calculate soil decomposition.
    loss = KS * X[:, 1]

    # Identify the maximum deficit for each carbon stock.
    peak = np.argmax(deficit, axis=0)

    print("\nQuestion 2. Ecosystem Recovery Following Drought")
    print("Time is measured from the end of drought.")

    # Evaluate soil carbon balance immediately after drought.
    print(f"\nLitter input = {litter[end]:.5f}")
    print(f"Soil decomposition = {loss[end]:.5f}")

    print(
        f"dS/dt = {litter[end] - loss[end]:.5f} "
        "kg C m^-2 yr^-1"
    )

    # Create three panels for NPP, carbon fluxes,
    # and percentage carbon deficits.
    fig, (a, b, c) = plt.subplots(
        3, 1,
        figsize=(10, 8),
        layout="constrained",
        height_ratios=[1, 1.3, 1.8]
    )

    # Highlight the drought period.
    for ax in (a, b, c):

        ax.axvspan(
            -DURATION,
            0,
            color="#f4dfb4",
            alpha=0.7
        )

        ax.axvline(
            0,
            color="gray",
            ls=":"
        )

        ax.set_xlim(
            -6,
            52 if ax is c else 24
        )

        ax.grid(axis="y", alpha=0.25)

    # Panel A: Net primary production
    a.stairs(
        P,
        years,
        baseline=None,
        color="black"
    )

    a.set_ylim(0.2, 0.7)
    a.set_ylabel("NPP\n(kg C m$^{-2}$ yr$^{-1}$)")

    # Panel B: Carbon fluxes into and out of soil
    b.plot(
        years,
        litter,
        color=COLORS[0],
        label="Litter input"
    )

    b.plot(
        years,
        loss,
        "--",
        color=COLORS[1],
        label="Soil loss"
    )

    # Mark the time when soil carbon reaches its minimum.
    k = peak[1]

    b.plot(
        years[k],
        loss[k],
        "ko",
        ms=4,
        label=f"Minimum soil C at +{years[k]:.2f} yr"
    )

    b.set_ylabel("Flux\n(kg C m$^{-2}$ yr$^{-1}$)")

    b.legend(
        loc="lower right",
        frameon=False,
        ncol=3,
        fontsize=9
    )

    # Panel C: Percentage deficits and recovery times
    for j, name in enumerate(NAMES):

        k = peak[j]

        # Calculate recovery relative to the 1% threshold.
        r = recovery(pct[:, j], end)

        print(f"\n{name}")
        print(
            f"Maximum deficit = "
            f"{deficit[k, j]:.4f} kg C m^-2"
        )

        print(
            f"Maximum percentage deficit = "
            f"{pct[k, j]:.2f}%"
        )

        print(
            f"Time of maximum deficit = "
            f"{years[k]:.2f} years"
        )

        print(f"Recovery time = {r:.2f} years")

        # Mask zero deficits because the vertical axis
        # uses a logarithmic scale.
        values = np.ma.masked_less_equal(
            pct[:, j],
            0
        )

        c.plot(
            years,
            values,
            STYLES[j],
            color=COLORS[j],
            label=f"{name}  {r:.2f} yr"
        )

        # Mark the recovery time.
        c.plot(
            r,
            1,
            "o",
            color=COLORS[j]
        )

    # Show the 1% recovery threshold.
    c.axhline(
        1,
        color="black",
        ls=":",
        lw=1
    )

    c.set_yscale("log")
    c.set_ylim(0.3, 32)

    c.set_yticks(
        [0.5, 1, 2, 5, 10, 20],
        labels=["0.5", "1", "2", "5", "10", "20"]
    )

    c.set_ylabel("Deficit (%)")
    c.set_xlabel("Years relative to drought end")

    c.legend(
        frameon=False,
        loc="upper right"
    )

    save_plot(fig, "02_baseline.png")


# ============================================================
# Question 3. Effects of Drought Intensity and Duration
# ============================================================

def intensity_duration():
    """
    Investigate how drought intensity and duration influence
    total ecosystem carbon loss and recovery time.

    Evaluate all 25 combinations of five NPP reductions and
    five drought durations.
    """

    reductions = [0.20, 0.35, 0.50, 0.65, 0.80]
    durations = [1, 2, 3, 4, 5]

    # Allocate arrays for the two heatmaps.
    gaps = np.empty(
        (len(reductions), len(durations))
    )

    times = np.empty_like(gaps)

    print("\nQuestion 3. Drought Intensity and Duration")
    print("\nEqual cumulative NPP reductions")

    # Run every combination of intensity and duration.
    for i, f in enumerate(reductions):

        for j, d in enumerate(durations):

            _, P, _, end, deficit, pct = experiment(f, d)

            # Total ecosystem carbon deficit at drought end.
            gaps[i, j] = deficit[end, 2]

            # Total ecosystem carbon recovery time.
            times[i, j] = recovery(
                pct[:, 2],
                end
            )

            # Compare two droughts with equal cumulative
            # reductions in NPP.
            if (f, d) in [(0.80, 1), (0.20, 4)]:

                # Integrate the missing NPP during drought.
                missed = DT * np.sum(
                    P0 - P[:end]
                )

                # Reduced soil carbon storage decreases
                # decomposition relative to the control.
                #
                # Backward Euler evaluates decomposition
                # using the updated soil carbon stock.
                avoided = DT * KS * np.sum(
                    deficit[1:end+1, 1]
                )

                # Verify that the total deficit equals
                # missing NPP minus avoided decomposition.
                np.testing.assert_allclose(
                    gaps[i, j],
                    missed - avoided,
                    atol=1e-10
                )

                print(f"\nNPP reduction = {f:.0%}")
                print(f"Duration = {d} years")
                print(f"Missing NPP = {missed:.4f}")
                print(f"Avoided decomposition = {avoided:.4f}")

                print(
                    f"Total carbon deficit = "
                    f"{gaps[i, j]:.4f} kg C m^-2"
                )

                print(
                    f"Recovery time = "
                    f"{times[i, j]:.2f} years"
                )

    # Create the two heatmaps.
    fig, axes = plt.subplots(
        1, 2,
        figsize=(10, 4.5),
        layout="constrained"
    )

    titles = (
        "Total C deficit at drought end (kg C m$^{-2}$)",
        "Total C recovery time (yr)"
    )

    # Use separate color scales for carbon loss
    # and recovery time.
    for ax, data, title, fmt in zip(
        axes,
        (gaps, times),
        titles,
        (".3f", ".1f")
    ):

        vmax = np.nanmax(data)

        ax.imshow(
            data,
            origin="lower",
            cmap="Blues",
            vmin=0,
            vmax=vmax,
            aspect="auto"
        )

        # Display the numerical value inside each cell.
        for i, j in np.ndindex(data.shape):

            value = data[i, j]
            label = format(value, fmt)

            # Identify cases without recovery or cases
            # that never exceed the recovery threshold.
            if np.isnan(value):
                label = "No return"

            elif data is times and value == 0:
                label = "0 (in band)"

            # Change text color to maintain readability.
            color = (
                "white"
                if value > 0.55 * vmax
                else "black"
            )

            ax.text(
                j,
                i,
                label,
                ha="center",
                va="center",
                color=color,
                fontsize=9
            )

        ax.set_xticks(
            range(len(durations)),
            labels=durations
        )

        ax.set_yticks(
            range(len(reductions)),
            labels=[f"{f:.0%}" for f in reductions]
        )

        ax.set_title(title)
        ax.set_xlabel("Duration (yr)")

    axes[0].set_ylabel("NPP reduction")

    save_plot(fig, "03_intensity_duration.png")


# ============================================================
# Question 4. Soil Decomposition and Recovery Threshold
# ============================================================

def soil_sensitivity():
    """
    Investigate the sensitivity of soil carbon recovery to
    different decomposition rates and recovery thresholds.

    Each decomposition rate uses its own equilibrium carbon
    stocks and corresponding control simulation.
    """

    rates = [0.02, 0.05, 0.10]

    fig, axes = plt.subplots(
        1, 2,
        figsize=(10, 4.5),
        layout="constrained"
    )

    print("\nQuestion 4. Soil Decomposition and Recovery")

    # Repeat the reference drought experiment using
    # three different soil decomposition rates.
    for ks, color, style in zip(
        rates,
        COLORS,
        STYLES
    ):

        years, _, _, end, deficit, pct = experiment(
            ks=ks
        )

        # Identify the maximum soil carbon deficit.
        k = np.argmax(deficit[:, 1])

        print(f"\nSoil decomposition rate = {ks:.2f} yr^-1")

        print(
            f"Equilibrium soil carbon = "
            f"{P0 / ks:.2f} kg C m^-2"
        )

        print(
            f"Maximum soil deficit = "
            f"{deficit[k, 1]:.4f} kg C m^-2"
        )

        print(
            f"Maximum percentage deficit = "
            f"{pct[k, 1]:.2f}%"
        )

        print(
            f"Time of maximum soil deficit = "
            f"{years[k]:.2f} years"
        )

        # Compare the original 1% threshold with the
        # more restrictive 0.5% threshold.
        for threshold in (1.0, 0.5):

            times = [
                recovery(series, end, threshold)
                for series in pct.T
            ]

            print(f"\nRecovery threshold = {threshold:g}%")

            # Report recovery times for all three stocks.
            for name, r in zip(NAMES, times):

                if np.isfinite(r):
                    print(f"{name}: {r:.2f} years")
                else:
                    print(f"{name}: No recovery")

            # Determine how long the management agency
            # should monitor both carbon pools under
            # the reference decomposition rate.
            if ks == KS and np.all(
                np.isfinite(times[:2])
            ):

                monitoring = int(
                    np.ceil(max(times[:2]))
                )

                print(
                    f"Recommended monitoring period: "
                    f"{monitoring} years"
                )

        # Plot absolute and relative soil carbon deficits.
        for ax, values in zip(
            axes,
            (deficit[:, 1], pct[:, 1])
        ):

            ax.plot(
                years,
                values,
                style,
                color=color,
                lw=2,
                label=f"{ks:.2f} yr" + r"$^{-1}$"
            )

            # Mark the maximum soil carbon deficit.
            ax.plot(
                years[k],
                values[k],
                "o",
                color=color
            )

    # Format both panels.
    for ax in axes:

        # Mark the end of drought.
        ax.axvline(
            0,
            color="gray",
            ls=":"
        )

        ax.set_xlim(-DURATION, 70)
        ax.set_ylim(bottom=0)

        ax.set_xlabel(
            "Years relative to drought end"
        )

        ax.grid(axis="y", alpha=0.25)

    # Left panel: absolute soil carbon deficit.
    axes[0].set_ylabel(
        "Soil deficit (kg C m$^{-2}$)"
    )

    axes[0].legend(
        title="Soil decay rate",
        frameon=False
    )

    # Right panel: percentage soil carbon deficit.
    axes[1].set_ylabel(
        "Soil deficit (% of control)"
    )

    # Add the original recovery threshold.
    axes[1].axhline(
        1,
        ls=":",
        color="black",
        lw=1
    )

    save_plot(fig, "04_soil_rates.png")


# ============================================================
# Run all experiments
# ============================================================

if __name__ == "__main__":

    # Question 1
    validate()

    # Question 2
    baseline()

    # Question 3
    intensity_duration()

    # Question 4
    soil_sensitivity()

    # Display the output directory.
    print("\nAll simulations completed.")
    print("Figures saved in:", OUT.resolve())

    # Display all four figures.
    plt.show()