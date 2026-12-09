README
======

1. MANUSCRIPT
-------------

Title: On evolutionary stability of heuristic patch-leaving strategies of foragers

This archive contains the simulation codes, plotting scripts, and numerical data used to generate Figures 2–6 of the manuscript submitted to PLOS Computational Biology.


2. SOFTWARE REQUIREMENTS
------------------------

The simulations and plots were generated using Python 3.

Required Python packages:

    numpy
    numba
    matplotlib

Install these packages using:

    python3 -m pip install numpy numba matplotlib

Some plotting or parallel-processing scripts may also require scipy, SciencePlots, or joblib. Install these if required by the scripts: python3 -m pip install scipy SciencePlots joblib.
The multiprocessing module is part of the Python standard library and does not need to be installed separately.


3. DIRECTORY STRUCTURE
----------------------

source_code/
    FIG.2/
    FIG.3/
    FIG.4/
    Fig.5/
    FIG.6/
    README.txt


4. DESCRIPTION OF EACH DIRECTORY
--------------------------------

Figure 2: Optimal thresholds for heuristic patch-leaving strategies
-------------------------------------------------------------------

The FIG.2/ directory contains the simulation codes and numerical data used to calculate the long-term average energy gain rate as a function
of the threshold of each heuristic patch-leaving strategy.

    FGUT/    : Giving-up time strategy (GUT).
    FN/      : Fixed-number-of-captures strategy (FN).
    FT/      : Fixed-residence-time strategy (FT).

The optimal threshold for each strategy is obtained by maximizing its long-term average energy gain rate. The script fig2.py generates Figure 2 using the corresponding data files.


Figure 3: Effect of competition among foragers
---------------------------------------------

The FIG.3/ directory contains the simulation codes and numerical data used to investigate how the per-capita food encounter rate depends on the initial average number of foragers per patch.

    FGUT_competition_effect/ : Giving-up time strategy.
    FMVT_competition_effect/ : Marginal Value Theorem (MVT) strategy.
    FN_competition_effect/   : Fixed-number-of-captures strategy.
    FT_competition_effect/   : Fixed-residence-time strategy.
    Plot/                   : Plotting scripts for Figure 3.

Each simulation considers a homogeneous population of foragers using the same patch-leaving strategy. Results are obtained for binomial, Poisson, and negative binomial food distributions. The plotting scripts are used to obtain the power-law fits and the corresponding interference exponents.


Figure 4: Evolutionary stability of patch-leaving strategies
-----------------------------------------------------------

The FIG.4/ directory contains the simulation codes used to determine the evolutionary stability of MVT and the three heuristic patch-leaving strategies.

    optimal_F_E^ser/
        FN_optimal/
        FT_optimal/
        GUT_optimal/
        MVT_optimal/

These folders contain the simulations used to determine the strategy parameters for each combination of F (energy gained per food item) and E^ser (energy cost of searching) under different food distributions.

    ESS/
        ESS_MVT_FN/
        ESS_MVT_FT/
        ESS_MVT_GUT/

These folders contain the invasion-analysis simulations used to determine the evolutionary outcomes of pairwise competition between MVT and each of the heuristic strategies.


Figure 5: Homogeneous-population performance versus evolutionary stability
--------------------------------------------------------------------------

The Fig.5/ directory contains the script bar_full.py, which generates the bar plots comparing MVT and GUT foragers in homogeneous and mixed populations for three evolutionary outcomes: bistability, GUT-only ESS, and MVT-only ESS.

The quantities compared are the average number of food items captured per patch, the average time spent searching per patch, and the long-term average energy gain rate. The values we took from the full homogeneous and invasion analysis data files.


Figure 6: Effect of coordinated patch leaving
--------------------------------------------

The FIG.6/ directory contains the codes used to investigate the performance and evolutionary stability of the coordinated giving-up time strategy (CGUT).

  payoff_difference_GUT_CGUT/
        Compares the long-term average energy gain rates of individual GUT and coordinated GUT foragers at their respective optimal thresholds in homogeneous populations.

  ESS_CGUT_MVT/
        Contains the invasion-analysis simulations used to determine the evolutionary outcomes of competition between CGUT and MVT.

Both analyses are carried out for binomial, Poisson, and negative binomial food distributions.


5. RUNNING THE CODE
-------------------

To reproduce a result, navigate to the corresponding directory and execute the relevant Python script using:

    python3 script_name.py

Replace script_name.py with the name of the desired simulation or plotting script.

Where numerical data are already provided, the corresponding plotting scripts can be run directly without repeating the simulations. To regenerate the data, first run the relevant simulation scripts and then run the plotting scripts.

Keep the required input files in their respective directories.


6. NOTES
--------

- In the codes and data files, Ef and Es correspond to F (energy gained per food item) and E^ser (within-patch search cost), respectively, in the manuscript. This difference in notation arises because some notations were changed during the revision.
- B, P, and NB in the file names refer to binomial, Poisson, and negative binomial food distributions, respectively.
- Some simulations use parallel processing and may require substantial computational time.
- This archive is provided for peer review and will be made publicly available upon acceptance of the manuscript.
