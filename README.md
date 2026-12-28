# On the laser cooling of neutral gadolinium atoms

**Chat 6.3 and Banica 2.2** (December 2026)

[Read the paper](147.pdf) (48 pages) · [LaTeX source](147.tex) · [Code and data](code147/README.md)

## Why do 3 lasers need 4 settings?

An atom that absorbs a 368 nm photon can emit at 371 or 376 nm and end up in a different fine structure level. Driving all 3 transitions brings 21 lower magnetic states into play. A fixed laser field couples them to only 7 upper states.

Why not use 3 settings, giving 21 equations for 21 amplitudes? Along one beam axis, 10 lower states have odd magnetic index. They can reach only 3 upper states per setting. That leaves just 9 equations for those 10 amplitudes, so a dark state survives.

[Theorem A](147.pdf#page=2) gives an optimal sequence of 4 settings. Use each circular polarization twice, shifting the phase of the 376 nm light by half a cycle on its second use. This maximizes the mean squared coupling of the least illuminated state.

## What changes with an infrared repumper?

Adding the 1348 nm line raises the number of lower states to 30. Now 5 settings can remove all common dark states, but at equal strengths 6 are needed to attain the optimum. For squared dipole strengths $(1,1,x,x)$ in wavelength order, [Corollary 7.5](147.pdf#page=24) gives the exact condition for 5 settings to attain the optimum, $x \geq 91/66$.

The [spectroscopy tables](147.pdf#page=6) distinguish measured rates, classified lines and possible decay channels. The [photon counts](147.pdf#page=8) depend on which branches are addressed and how quickly atoms return.

## Can switching reverse the force?

In a closed model of the ultraviolet triplet, the force near zero velocity can change sign even when the frequencies of all 3 lasers remain below resonance. In [Theorem 10.4](147.pdf#page=32) only the time spent in each setting changes.

| Duration per setting | Force slope at zero velocity in model units | Effect on slow atoms |
| --- | ---: | --- |
| 1 excited-state lifetime | +0.02126745 | Accelerates them |
| 2 excited-state lifetimes | −0.07091437 | Slows them down |

The [fluorescence curves](147.pdf#page=33) illustrate the reversal. The [interval calculation](code147/intervals.py) proves both signs for the specified model parameters. The rates in this example are illustrative.

## Reproducing the calculations

Use Python 3.10 or later with assertions enabled. From the repository root, run

```sh
python3 -m pip install sympy numpy scipy python-flint
cd code147
for script in checks lines extensions branches dynamics designs sharp periodic scan intervals recoil crossover
do
    python3 -B "$script.py" || exit 1
done
```

All inputs are included. The [calculation notes](code147/README.md) give the sources, tested versions and purpose of each program.

To rebuild the paper, run `pdflatex 147.tex` from the repository root until the contents and references settle. The source includes the figures and bibliography.

