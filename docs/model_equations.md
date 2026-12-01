# Model equations and parameter meanings

## One-compartment oral model

The model assumes first-order absorption from an oral depot and first-order elimination from a single apparent central compartment:

\[
\frac{dA_g}{dt}=-K_a A_g
\]

\[
\frac{dA_c}{dt}=K_a A_g-K_e A_c
\]

\[
C(t)=\frac{A_c(t)}{V/F}, \qquad K_e=\frac{CL/F}{V/F}
\]

The analytical concentration-time expression for a single dose is:

\[
C(t)=\frac{Dose}{V/F}\frac{K_a}{K_a-K_e}
\left(e^{-K_e t}-e^{-K_a t}\right)
\]

Parameters:

- `Ka`: first-order absorption rate constant (h⁻¹).
- `CL/F`: apparent oral clearance (L/h).
- `V/F`: apparent oral volume of distribution (L).
- `Ke`: elimination rate constant (h⁻¹), equal to `(CL/F)/(V/F)`.
- `t½`: terminal half-life, `ln(2)/Ke` for this one-compartment model.

Because only oral data are simulated and absolute bioavailability is not separately specified in the analysis, the fitted values are apparent parameters. The generator uses F = 1 as a mathematical convention for creating this synthetic dataset; this does not establish the bioavailability of caffeine in real people.

## Two-compartment oral model

The model tracks an oral depot (`Ag`), a central compartment (`Ac`), and a peripheral compartment (`Ap`):

\[
\frac{dA_g}{dt}=-K_a A_g
\]

\[
\frac{dA_c}{dt}=K_a A_g-(k_{10}+k_{12})A_c+k_{21}A_p
\]

\[
\frac{dA_p}{dt}=k_{12}A_c-k_{21}A_p
\]

where:

\[
k_{10}=\frac{CL/F}{V_c/F},\quad
k_{12}=\frac{Q/F}{V_c/F},\quad
k_{21}=\frac{Q/F}{V_p/F}
\]

and central concentration is `Ac/(Vc/F)`. The ODEs are integrated using `scipy.integrate.solve_ivp`.

## Model fitting

The optimization minimizes unweighted residuals between the model-predicted and observed synthetic cohort-mean concentrations:

\[
RSS=\sum_{i=1}^{n}(C_{obs,i}-C_{pred,i})^2
\]

Positive parameters are optimized on a log scale. RMSE and MAE describe in-sample fit error. AIC and BIC penalize the number of fitted parameters. Their comparison is only meaningful for the same observations and compatible likelihood/error assumptions.
