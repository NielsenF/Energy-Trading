# Direct battery scheduler for Gradescope

The ZIP root contains schedule_lossless.py and schedule_lossy.py. Each exports the
nine-argument function named after the file and returns a (24, 1) NumPy array.
Both import direct_runtime.py and load the matching 14 weights from
direct_weights.npz relative to the module. Positive actions charge the battery.
The evaluator supplies starting energy each day. No data CSV, network, solver,
or training is used during scheduling.

## Model

The policy combines standardized forecast load and mean historical hourly price,
two daily sine/cosine pairs, four-hour historical-profile upside and downside,
seven-day one-hour price direction, one-hour forecast load ramp, and two monthly
timing features. The final weight acts on the current stored energy. Each
proposed exchange is 2.5 times the hyperbolic tangent of the weighted score.
It is clipped to the current power and energy limits. Charge and discharge
efficiencies are each 1 for lossless and each 0.95 for lossy.

A single pooled policy per battery type is used throughout the year. The two
weight vectors were independently fitted on all 366 released training days with
seed 42. The seven initial-history days provide inputs only. The fitting loss is
negative average daily cash on the continuous training trajectory, starting at
5 MWh once. Optimization uses SciPy differential_evolution with maxiter=100,
popsize=6, tol=0.01 and polish=False. See fit_direct.py for initial values and bounds.

## Offline reproduction in a Codespace

Tested with Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0. Only NumPy and the
Python standard library are needed for scheduling and local replay. From the
directory containing this README, with the two released CSV files in the project root:

    python check_direct.py --data-dir /workspaces/Energy-Trading

Expected local revenue for the packaged parameters over 366 days, starting full once:
lossless $117,742.29 and lossy $104,400.28. These are in-sample interface checks.
To reproduce training separately, writing a fresh parameter archive:

    OPENBLAS_NUM_THREADS=1 python fit_direct.py --data-dir /workspaces/Energy-Trading --output refit_weights.npz

The entry points use direct_weights.npz. Retain the development branch for earlier
experiments, model comparisons and parameter selection.

## Attribution and assistance

Numerical computations use NumPy and training uses SciPy differential evolution.
Scheduling follows the course battery specification and uses only the supplied
data. OpenAI assistance was used to develop and reconstruct the direct-policy
features, fit the final parameters, package the entry points, and check feasibility
and revenue. The team should review the implementation and update its own
project-wide disclosure to reflect actual usage.
