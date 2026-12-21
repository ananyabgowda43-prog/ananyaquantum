# Quantum Random Number Generator (QRNG)

An intermediate-level educational project demonstrating a simulator-based quantum random bit generation pipeline with statistical analysis.

## Features

- 8-qubit circuit using Hadamard gates and measurement
- 4,096-shot ideal simulation (32,768 measured bits)
- Classical pseudo-random comparison stream
- Shannon entropy, Pearson chi-square and Wald-Wolfowitz runs test
- Quantum/classical frequency comparison graph
- Asymmetric readout-noise simulation
- Von Neumann debiasing demonstration
- Bounded integer generation using rejection sampling
- Demonstration hexadecimal conversion

## Requirements

Python 3.10 or later is recommended. Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Run

```bash
python qrng_project.py
```

The program prints the circuit and statistical summaries and saves `quantum_vs_classical.png` in the current directory.

## Run in Google Colab

Upload `qrng_project.py` and `requirements.txt`, install requirements with `!pip install -r requirements.txt`, then run `!python qrng_project.py`.

## Important limitation

This project uses Qiskit Aer simulation. Simulator-generated outputs demonstrate quantum-circuit behavior but are not a source of genuine physical quantum entropy. Statistical tests do not prove randomness or cryptographic security. Do not use the demonstration hexadecimal token as a production cryptographic key.
