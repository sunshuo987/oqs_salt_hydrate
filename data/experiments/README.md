# O–H excited-state absorption and lifetime calibration

The four files contain exported Grace data for NaCl and NaBr dihydrates.
Each `*_exp.dat` file gives delay in ps, signal and exported uncertainty.
Each `*_fit.dat` file gives delay in ps and the fitted signal. The source
project labels the signal as ln(T/T₀). The
[plotting script](../../workflow/plotting/experimental_comparison.py) divides
each signal, fit and uncertainty by the magnitude of the fitted minimum
for that salt. It applies no additional time shift or refitting.

| Sample | Measurement and fit in the source Grace project | Processing notes |
| --- | --- | --- |
| NaCl | G0.S4 and G0.S10 | The probe was at 3180 cm⁻¹. Relative to the earlier export, the signal was scaled by −3.702 and the delay shifted by −0.104 ps. The uncertainty column was unchanged, so its scale needs confirmation before use in a weighted fit. |
| NaBr | G0.S6 and G0.S9 | The source legend gives an incomplete probe frequency. These points differ from the trace in Fig. 2(d) of the 2012 conference paper. |

The experimental analysis accounts for the contribution of ice melting.
The reference calculation takes the resulting lifetimes as inputs.
The exported curves alone do not reproduce the correction.
The [configuration](../../workflow/config.py) records the values used in the fit.

| Sample | O–H lifetime (ps) | Source |
| --- | --- | --- |
| NaCl | 5.1 ± 1.0 | J. C. Werhahn, *Theoretical & experimental investigations of hydrogen bonded systems from cluster to bulk*, doctoral dissertation, Technical University of Munich (2012) |
| NaBr | 5.7 ± 1.0 | J. C. Werhahn, S. S. Xantheas and H. Iglev, [Research in Optical Sciences, JT2A.45 (2012)](https://doi.org/10.1364/HILAS.2012.JT2A.45) |

The experimental O–H band positions supplied for comparison are 3426, 3430
and 3452 cm⁻¹ for NaCl, NaBr and NaI, respectively. No NaI lifetime is used
for calibration. The [infrared absorption figure](../artwork/infrared_absorption.pdf)
is supplied artwork.
