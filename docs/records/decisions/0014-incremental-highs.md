# 0014. Use incremental HiGHS simplex for stabilizer robustness

Date: 2026-12-08. Status: accepted in this change.

Computing robustness for one noisy logical state requires a sequence of closely related linear programs. Pricing finds stabilizer constraints to append to a restricted master. Moving to the next noise strength changes the objective. Declare `highspy>=1.13.1`, the MIT-licensed Python bindings for HiGHS. The public API lets the solver edit rows and costs in place and resume from the previous simplex basis. Each independent encoder and noise cut starts a fresh master. This adds one native wheel to the runtime dependencies. [HiGHS Python interface](https://ergo-code.github.io/HiGHS/dev/interfaces/python/example-py/) · [MIT license](https://github.com/ERGO-Code/HiGHS/blob/master/LICENSE.txt)

SciPy's public `linprog(method="highs")` takes a complete model on each call and exposes no reusable HiGHS basis. We keep it for the small, complete two- and three-qubit polytopes and the independent four-qubit primal test. Materializing the full polytope at six logical qubits would require 315,057,600 stabilizer columns before including their negatives. Streaming the pricing step keeps that dictionary out of the master. [SciPy HiGHS interface](https://docs.scipy.org/doc/scipy/reference/optimize.linprog-highs.html)

On the same four CPU cores and software versions, two eight-qubit encoders at five strengths on both noise cuts took 68.5 s with the previous solver and 19.6 s with the revised solver. Peak process RSS was 439 and 450 MiB, respectively. Their largest absolute robustness difference was about 1.02 × 10⁻¹⁰. This 3.5-fold end-to-end speedup includes changes to pricing and symmetry reduction as well as incremental simplex.

To isolate solver-state reuse, we repeated the same workload in both orders with the revised implementation. Clearing the HiGHS solver state before each solve, while keeping the model and pricing code, took 33.2–36.8 s. Reusing the state took 16.3–18.1 s. Both pairs agreed within 6.51 × 10⁻¹⁰ in robustness.
