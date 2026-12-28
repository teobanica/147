# On the laser cooling of neutral gadolinium atoms

## Running the checks

Use Python 3.10 or later with SymPy, NumPy, SciPy and python-flint. The checks were tested with Python 3.12.16, SymPy 1.14.0, NumPy 2.3.5, SciPy 1.17.0 and python-flint 0.9.0. All model inputs are included. After installation the scripts run offline. Keep the twelve Python files together and leave assertions enabled.

```sh
python3 -m pip install sympy numpy scipy python-flint
for script in checks lines extensions branches dynamics designs sharp periodic scan intervals recoil crossover
do
    python3 -B "$script.py" || exit 1
done
```

Each script can also be run separately in this directory. The programs print their results to standard output. The periodic scans, interval bounds and determinant computations take most of the time. Allow several minutes for the full run.

## Spectroscopy and angular momentum in checks.py

- The spectroscopy checks cover thermal populations, line assignments, ionization thresholds, beam spectral densities, magnetic scales, recoil, first escape and hyperfine weights. Wavelengths quoted in air are distinguished from the vacuum wavelengths used for recoil.
- The six rates for the 423 nm model come from the column headed “Lawl.” in [C. A. Ryder](https://www.uwindsor.ca/people/rehse/sites/uwindsor.ca.people.rehse/files/caleb_ryder_wsu_dissertation_2011.pdf#page=313). The manuscript discusses differences between sources, missing branches and cascade return. The first-escape calculation conditions on the listed lines.
- The matrix checks use exact Clebsch-Gordan coefficients in the emission convention, with magnetic indices in increasing order in each color. They cover complete triples at integer spins 1, 2, 3, 4 and 7 and half-integer spins 3/2 through 9/2, plus the 30- and 82-dimensional examples. The general proofs are in the paper.

## Other programs

- lines.py contains the 210 NIST ASD Gd I levels up to the higher of the two upper energies. It reproduces the parity and angular momentum counts, the visible wavelength list, and comparisons with the assignments in H. N. Russell, JOSA 40 (1950), 550-575 and the infrared data of Outred. The counts describe possible branches. No missing rate is assigned a numerical value.
- branches.py checks the exact ranks of all six lists in the expanded comparison and the optimal bounds for the three blue lists using disjoint Fourier coordinates.
- extensions.py compares the NIST level differences with both Outred wavenumbers. It checks the six-setting optima for the four- and six-color problems by summing Fourier characters exactly. It also checks the five-setting common-polarization construction for higher spins.
- dynamics.py checks the five-setting construction with independent polarizations, the obstruction at spin 3, the alternating resonant pulse products, the prompt recycling bound, the weak-field trace formula on a coherent state, the power allocation, and the selected squared 6j symbols. The test parameters for the force are dimensionless examples, not fitted atomic parameters.
- designs.py verifies the common polarization design at spins 4 and 5, the higher spin inequalities and the five-setting construction for two spin-4 colors. The unscaled least eigenvalue on the pair is 33/364.
- sharp.py checks the Clebsch-Gordan products and exact algebra in the proof of the matching upper bound on the pair.
- periodic.py evolves the 28-state density matrix, its derivative and the two integrated observables. It checks convergence, trace, positivity at the period boundary, force balance and the force slope by finite differences. These floating point tests are illustrative. The existence and uniqueness proof is analytic.
- scan.py computes the two fluorescence curves and the sampled peak positions, the dark fixed-space dimensions for two settings, and the relaxation rates in both parity sectors. The final 71 rows contain the detuning parameter and the two populations in the figure. These results use floating point arithmetic.
- intervals.py proves the switch of sign with the same wave numbers and detunings at durations 1 and 2. It also checks the two slopes with unchanged phases at different middle detunings. It uses 128-bit complex balls in python-flint. The only role of SymPy here is to supply exact Clebsch-Gordan coefficients. The code constructs the generators on matrix units, uses even differences of magnetic indices, differentiates the period propagation, and checks strict bounds on the slopes by interval comparisons.
- recoil.py computes the no-photon probabilities for the three-pulse experiment, checks the characteristic polynomials and the order reversal after four periods, and prints the points for the plot. It then builds the emission and absorption matrices for nuclear spin 0 and 3/2 and solves for the stationary distributions at scattering events.
- crossover.py uses rational arithmetic for both sets of branching fractions. It compares the diffusion ratios at relative illuminations 1 and 20, folds the magnetic states by reflection, reconstructs the determinant from 43 integer evaluations and checks the signs of its coefficients and the two brackets for the positive roots. Values printed as decimals are for readability.

The scripts are computational checks of the models in the manuscript. They do not model an apparatus, infer an unmeasured infrared rate, or estimate an equilibrium temperature.
