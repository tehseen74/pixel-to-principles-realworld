import streamlit as st


def render():
    st.markdown("## Methodology")
    t1, t2, t3, t4 = st.tabs(["Computer vision", "Symbolic regression", "Discovery process", "Limitations"])
    with t1:
        st.markdown("""
**Colour tracking (OpenCV, CPU only).** Each frame is converted to HSV; pixels inside the chosen hue/saturation/value
range form a binary mask (optionally restricted to a region of interest). The centroid of the largest connected blob
is the object position. No learned detector is used.

**Calibration.** Pixel positions become metres through `x = (px − origin_x)/s`, `y = (origin_y − py)/s`, with `s`
pixels per metre. `s` comes from a known reference length in the frame or is entered directly. The y-axis points *up*.
Time comes from the frame index and the frame rate and starts at the first detection.

**Derived motion.** Velocity and acceleration are numerical derivatives (central differences, optional Savitzky–Golay
smoothing). Differentiation amplifies noise, so these are for inspection; **discovery uses raw positions only**.
""")
    with t2:
        st.markdown("""
**Genetic-programming symbolic regression (gplearn).** A population of expression trees built from `+ − ×` and the
variables `t, x0, y0, vx, vy` is evolved by selection, crossover and mutation. A parsimony penalty favours shorter
expressions. Because the search space is expressions, not a fixed formula with free constants, the result can have
any polynomial form.

**Post-processing.** Evolved constants are re-fitted by least squares, the expression is expanded to a sparse polynomial,
and terms are removed one at a time if that does not worsen error on validation experiments. Several seeds and
parsimony values are tried and candidates are ranked by validation RMSE × (1 + penalty × terms).

**Experiment parameters.** `x0, y0, vx, vy` are estimated per experiment from the first frames with a local polynomial fit
that assumes smoothness only, not a specific law.
""")
    with t3:
        st.markdown("""
1. Track every video → `(t, x, y)` in metres.
2. Hold out whole experiments (never frames) as a **test set**; they are not touched by any fitting step.
3. Split the remaining experiments into fit / validation for candidate selection and pruning.
4. Re-fit coefficients of the winning structure on all training experiments.
5. Score on held-out experiments: MAE, RMSE, R². Compare with the observed trajectories.

**Optional anchored refinement.** Fixes `y0 + vy·t` (and `x0 + vx·t`) with coefficient 1 because `y0`, `vy` are
*defined* as initial position and velocity, then evolves remaining terms and jointly refines each experiment's initial
conditions. Nothing about gravity is assumed, but the imposed structure means results are labelled separately.

**Reading the result.** For `y = y0 + vy·t + c·t²`, the implied constant acceleration is `2c`. That number is computed
from the discovered coefficient and your calibration, and is not compared with any "true" value inside the app.
""")
    with t4:
        st.markdown("""
- **Not proof of a law.** A good fit on a few similar experiments shows the expression describes that regime, not that a
  universal law was found. Extrapolation beyond the observed ranges is untested.
- **Small samples.** With few experiments, spurious terms can survive. Check term count and the sign/size of coefficients.
- **Calibration dominates units.** A wrong px/m scales every derived acceleration by the same factor. Lens distortion,
  perspective (camera not perpendicular to the motion plane) and a tilted camera are not corrected.
- **Frame rate.** Variable-frame-rate phone videos can have wrong timestamps; verify FPS in the Experiment Lab.
- **Colour tracking** needs a saturated, distinct object colour, reasonable lighting and no similar-coloured background.
- **Air drag, spin and other effects** are not modelled; the function set is polynomial only (no division, trig, exp).
- **Noise sensitivity** in the app perturbs held-out data *at test time* for a fixed model; it does not re-run discovery.
- **R² is unreliable** when the observed quantity barely varies (e.g. horizontal position in vertical free fall).
- **Synthetic data** are idealised renderings; strong results there say little about real footage.
""")
