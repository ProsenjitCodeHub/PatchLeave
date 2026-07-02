# README

## Manuscript

Title: On evolutionary stability of heuristic patch-leaving strategies of foragers

This archive contains the numerical codes used to generate the results and figures presented in the manuscript submitted to PLOS Computational Biology.

---

## Software Requirements

The simulations were performed using Python 3.

Required packages:

* numpy
* numba 
* matplotlib
* multiprocessing (if applicable)


These packages can be installed using:

pip install numpy numba matplotlib multiprocessing

---

## Directory Structure

source_code/

├── Figure2/

├── Figure3/

├── Figure4/

└── README.txt

---

## Figure Descriptions

### Figure 2: enregry gain curve to find the optimal parameter value

This folder contains the code used to compute and plot the long-term gain rate of different patch-leaving strategies as a function of their strategy parameters.

Subfolders:

* MVT/ : Marginal Value Theorem strategy
* GUT/ : Giving-Up Time strategy
* FN/ : Fixed Number of Captures strategy
* FT/ : Fixed Residence Time strategy

These subfolders contain the simulation and plotting codes alongwith the datas used to generate Figure 2 of the manuscript.

---

### Figure 3: Competition effects

This folder contains the code used to investigate the effect of competition on the performance of different patch-leaving strategies under different food distributions.

Subfolders:

* FGUT_competition_effect/
* FMVT_competition_effect/
* FN_competition_effect/
* FT_competition_effect/

These folders contain simulations of homogeneous populations consisting of Giving-Up Time, Marginal Value Theorem, Fixed Number of Captures, and Fixed Residence Time strategists, respectively for different food distribution within patches across habitat.

---

### Figure 4: Evolutionary stability analysis

This folder contains the invasion-analysis simulations used to determine the evolutionarily stable patch-leaving strategy under different food distributions.

The scripts in this folder generate the results presented in Figure 4 of the manuscript.

Subfolders:

* Optimal_Ef_Es/: Contains the simulations used to determine the optimal strategy threshold for each ((E_F,E_S)) parameter pair under the different food distributions considered in the study.

* ESS/: Contains the invasion-analysis simulations used to evaluate the evolutionary stability of the Marginal Value Theorem (MVT) strategy against alternative heuristic patch-leaving strategies across different (E_F,E_S) parameter combinations and food distributions.

---

## Running the Code

To reproduce a figure, navigate to the corresponding directory and execute the main Python script contained in that folder.

---

## Notes

* Random number seeds are fixed where necessary to ensure reproducibility.
* All parameter values used in the simulations correspond to those reported in the manuscript.
* The code has been provided for peer review and will be made publicly available upon acceptance of the manuscript.


