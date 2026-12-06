# E041-temperature-voting-v1

Pre-run,2026-12-04. D-E039. Codex at Spencer's >=92% request. Same four E037 members,
OOF fitting rows and category weights; no new encoders or test data. Fit one
temperature/member on fitting-only OOF NLL, logT bounded log(.25)..log4. Fixed
temperature-only variant preserves original q weights. Second variant optimizes
four positive global factors exp(a), a bounded +/-log4, class-normalized q*exp(a),
using L-BFGS-B,max200, fitting ensemble NLL+.01*mean(a^2). No grid/restarts or
main-validation fitting. Save params before validation reads. CPU1, small arrays,
then cached/fresh-image-output label/probability parity and source-bound manifests.
Report both outcomes, including negatives; fitting meta-NLL is not independentCV.
Current best966/1066; target981. E023 remains paused; E034/E040 continue.

Completed/verified: temperature-only962/1066 (90.2439%); temperature+global965
(90.5253%). Neither beats E037966. Temperatures in member order are
[.80214349,.86234265,1.17831983,1.38709147]; all members preserve argmax.
All fitting NLLs improve, but that does not establish validation accuracy gains.
Global optimization converged in7iterations, no parameter search/restarts.
Temperature-only corrects2/regresses6 versus E037; global corrects8/regresses9.
All source/fitting-fold/CP/ID/class/reload checks pass; actual fresh-image-output
maximum differences5.022e-7/3.306e-7. Fitted parameters were saved before main
validation reads. Code8891f56,66checks. Codex implemented, fit and verified.
Preserve E037; E042 remains the predeclared, not-refitted context combination.
