# Methods for the bias mitigation of quantum error mitigation methods

Software to run applications on IBM quantum computers / classical simulators using error mitigation methods which are improved through the use of benchmarking circuits. 

### Supported error mitigation options:
- Pauli Twirling
- Dynamical Decoupling
- TREX readout error mitigation
- Zero-noise extrapolation (ZNE)
- Inverted-circuit ZNE (iZNE)
- Benchmarked ZNE (bmZNE)
- Bias-mitigated ZNE / iZNE / bmZNE

### Supported benchmarking types:
1) Efficient compilation (IBM-specific): Application is compiled as efficiently as possible to the [CZ, Rz, X, SX] basis. Benchmarking circuits are obtained by changing all SX -> X gates to yield a classically simulable circuit.
2) Pauli rotation compilation (hardware-agnostic): Application is compiled in terms of Pauli rotations; each Pauli rotation is compiled to the hardware using the same structure of native gates. Benchmarking circuits are Clifford circuits which mirror application circuit structure but using different Pauli rotations.
3) Entangled benchmarks tailored for layered applications: Application of the form $L^{2N}$; benchmark is generated as $L^{-N} \cdot L^{N}$. 

### Typical workflow
1) Define your application circuit.
2) Define your error mitigation settings.
3) Generate circuits for hardware submission; perform sanity checks and submit to hardware.
4) Post-process hardware results, perform ZNE/iZNE/bmZNE, return results.

### Planned future updates:
- Ability to automatically pick the best QEM parameters based on performance on the benchmark circuits
- Ability to turn bias-migitation on/off

## Authors
Joseph Harris, Kevin Lively

## References
Joseph Harris, Kevin Lively, and Peter K Schuhmacher. Reducing Quantum Error Mitigation Bias Using Verifiable Benchmark Circuits (2026). [arXiv:2603.10224](https://arxiv.org/abs/2603.10224).
