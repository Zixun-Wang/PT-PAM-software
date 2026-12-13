# Supplementary Software

**Spontaneous phonon rotation in nonmagnetic P- and T-symmetric crystals**  
Zixun Wang and Andrew M. Rappe

This review package contains the core algorithms for Fig. 2, the MgO model in Fig. 3 and the modifications to Quantum ESPRESSO (QE) 7.0. The Python examples run without QE. The supplied coefficients and drive settings allow a direct calculation without access to a computing cluster.

## Quick start

Unzip the archive, open a terminal in the directory containing this file and use a fresh Python environment. The pinned versions were tested with Python 3.13.9. Use a new output directory for each run.

~~~sh
python -m pip install -r requirements.txt
python run_example.py --out results
~~~

The script writes periods.csv (drive-period averages), orbit.csv (the last full period) and summary.json under one directory per damping ratio. A run reuses and overwrites these output filenames. The two theoretical curves in Fig. 3b are obtained from periods.csv. Plot Q2 against Q1 in orbit.csv for Fig. 3c.

| Damping ratio | Drive force | Duration (ps) | Complete periods | Last ten periods, mean L_parallel (hbar per cell) |
|---|---|---|---|---|
| 0.0045 | 3.55637 | 55 | 613 | 2.10725 |
| 0.0090 | 3.80483 | 80 | 892 | 1.64809 |

These values are for the fitted model with the same damped position-Verlet step as the BOMD calculation. For comparison, summary.json also reports an independently refined continuous-time periodic orbit and its largest absolute Floquet multiplier. The continuous-time and finite-step angular momenta differ slightly. The continuous orbits should have maximum multiplier moduli near 0.9862 and 0.9726, respectively. This test concerns uniform motion only.

## Linear depolarization and conventions

The mass-weighted optical coordinates are sqrt(reduced mass) times the Mg minus O displacement in the frame [1,1,-2]/sqrt(6), [-1,1,0]/sqrt(2), [1,1,1]/sqrt(3). The units are angstrom sqrt(amu), meV and t0 = 0.32194 ps. Force is measured in meV/(angstrom sqrt(amu)). The fitted TO frequency is sqrt(k) in model units. Only the LO frequency is taken from parameters/dynmat_q111.out.

The two-coordinate model imposes Q3 = 0. The three-coordinate model (3mode_LO) adds (omega_LO^2 - k) Q3^2 / 2 to the full eighth-order Born-Oppenheimer potential. Both use the same lattice coefficients. The external drive acts on Q1 at 1.016 times the fitted TO frequency. The field amplitude rises as sin^2(pi t / (2 t_r)) over t_r = 30 t0 and then remains constant. Initially Q2 = 0.001, all other coordinates and velocities vanish. The step is 20 Rydberg time units. The physical drive forces are fixed inputs, independent of the threshold calculation.

## Thresholds and stability

~~~sh
python run_example.py --thresholds --out threshold_results
~~~

This slower option adds the two- and three-coordinate onset calculations at the two working points. threshold.py continues the nonrotating solution from weak drive, separates the transverse Floquet block, and refines the instability bracket to 0.1% in force. The lower branch ends in a fold jump at these working points. The three-coordinate critical forces are approximately 3.24 and 3.47, corresponding to reduced squared drives of 18.8 and 2.7. Small differences can arise within the numerical bracket. For a different positive damping ratio or frequency, call threshold.task_map with the argument tuple used in run_example.py. The full frequency grid and all 80 matched scan points are outside this compact example.

## Analytical model and Fig. 2

~~~sh
python -X utf8 analytical_model/fig2_twomode.py run --out figure2
~~~

Choose an empty or new directory. The script solves the rotating-wave response, classifies stability, checks eigenvalues and generates the panels, data tables and combined fig2ab.pdf. The code variable d denotes the reduced detuning delta. Font availability can affect appearance.

## Potential fit

model.py contains the invariant basis, weighted linear least-squares solver, gradient, Hessian, Newton shooting and Floquet analysis. The fit call is model.fitN(points, model.PN8, W_E=0.1). Each input record must supply q (three mode coordinates), E_meV (energy relative to equilibrium) and f (three projected forces). The dynamics read the ten fitted coefficients from parameters/params_R_ext10_deg8_refit.json. The frozen-phonon training and validation data are not bundled, so refitting the original DFT data requires separate data access.

## First-principles dynamics

The unified diff in qe_patch targets a clean QE 7.0 source tree. From the root of that tree, run the following with the actual path to the extracted package.

~~~sh
patch -p1 < /path/to/qe_patch/qe-7.0_pw_drive3.diff
./configure
make pw
~~~

Use the resulting patched bin/pw.x. The production executable was named pw_drive3.x. The changes add field forces through fixed Born charges, velocity damping, a linear longitudinal depolarization field, drive.out logging, a density broadcast between k-point pools and a lower bound on the diagonalization tolerance. The last two numerical changes are independent of drive.dat.

The supplied example is the high-damping two-atom calculation. In a separate run directory, place md.in and drive.dat together, create tmp and pseudo subdirectories and supply Mg_ONCV_PBE_sr.upf and O_ONCV_PBE_sr.upf (scalar-relativistic PBE, ONCVPSP 3.3.0) in pseudo. Run the patched executable with the MPI launcher suitable for the machine and redirect standard input from md.in. This is a full 82,684-step DFT calculation requiring HPC resources. Neither pseudopotentials nor first-principles trajectories are included. The patch was checked for applicability to the QE 7.0 source files. No new QE build or BOMD run was performed in preparing this package.

## Scope and provenance

The review modules extract the relevant routines from the production MgO fitting, dynamics and continuation scripts. The example driver uses the production time-stepping equations. Internal paths, unrelated workflows and alternative electrical boundary conditions have been removed. QE input paths are relative. The patch omits internal project labels. This package does not include the six-atom perturbation workflow, full scan database or raw DFT outputs. For additional data, contact Andrew M. Rappe at rappe@sas.upenn.edu.
