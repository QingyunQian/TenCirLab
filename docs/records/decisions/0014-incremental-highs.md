# 0014. Incremental simplex for stabilizer robustness

Date: 2026-12-08. Status: proposed.

Each round of stabilizer column generation edits a few constraints of the same linear program. Each point of a noise sweep changes only its objective. SciPy's public HiGHS interface accepts a complete model per call. Rebuilding it discards the simplex basis.

Use the MIT-licensed `highspy` package for the restricted master. Its public API supports two-sided rows, incremental insertion and deletion, objective changes and simplex basis reuse. The solver starts a fresh master for each independent encoder and channel. Two- and three-qubit systems keep their small full LP in SciPy. This adds a native wheel dependency for TenCirLab. The production solver and the full-primal reference test use supported solver settings. [HiGHS Python interface](https://ergo-code.github.io/HiGHS/dev/interfaces/python/example-py/) · [HiGHS license](https://github.com/ERGO-Code/HiGHS/blob/master/LICENSE.txt)
