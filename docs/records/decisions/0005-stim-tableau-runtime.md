# 0005. Declare the Stim tableau runtime

Date: 2026-12-04. Status: accepted in this change.

The monitored-circuit reproduction samples uniformly from the two-qubit Clifford group at up to 512 system qubits. TenCirLab uses the public TensorCircuit stabilizer circuit for gates, measurements and probe observables. That API delegates to Stim, an optional upstream dependency. Stim also provides the complete group modulo overall phase through `Tableau.iter_all(2)`. [TensorCircuit stabilizer API](https://github.com/tensorcircuit/tensorcircuit-ng/blob/master/tensorcircuit/stabilizercircuit.py) · [Stim](https://github.com/quantumlib/Stim)

Declare Stim in the project dependencies so a clean checkout runs the reproduction and its independent small-system checks. Enumerating the group once avoids building a custom Clifford sampler or weighting gates by their number of decompositions. Stim is Apache-2.0 licensed. [License](https://github.com/quantumlib/Stim/blob/main/LICENSE)
