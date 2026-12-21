"""Quantum Random Number Generator (QRNG) with Statistical Analysis.

Educational simulator project based on the supplied project brief.
A simulator is not a physical source of quantum entropy.
"""

import random
import numpy as np
import matplotlib.pyplot as plt
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, ReadoutError
from scipy.stats import chisquare, norm


def create_qrng_circuit(num_qubits: int = 8) -> QuantumCircuit:
    """Create an n-qubit circuit with Hadamard gates and measurements."""
    if num_qubits < 1:
        raise ValueError("num_qubits must be at least 1")
    qc = QuantumCircuit(num_qubits, num_qubits)
    for qubit in range(num_qubits):
        qc.h(qubit)
    qc.measure(range(num_qubits), range(num_qubits))
    return qc


def _measure_bits(shots: int, num_qubits: int, simulator: AerSimulator) -> str:
    if shots < 1:
        raise ValueError("shots must be at least 1")
    circuit = create_qrng_circuit(num_qubits)
    compiled = transpile(circuit, simulator)
    result = simulator.run(compiled, shots=shots, memory=True).result()
    measurements = result.get_memory()
    return "".join(
        bit for measurement in measurements
        for bit in measurement.replace(" ", "")
    )


def generate_quantum_bits(shots: int = 4096, num_qubits: int = 8) -> str:
    """Generate simulator measurement bits from an ideal circuit."""
    return _measure_bits(shots, num_qubits, AerSimulator())


def generate_classical_bits(length: int) -> str:
    """Generate a comparison stream using Python's pseudo-random module."""
    if length < 0:
        raise ValueError("length cannot be negative")
    return "".join(str(random.randint(0, 1)) for _ in range(length))


def calculate_entropy(bits: str) -> float:
    """Calculate binary Shannon entropy in bits per bit."""
    if not bits:
        return 0.0
    total = len(bits)
    entropy = 0.0
    for symbol in ("0", "1"):
        probability = bits.count(symbol) / total
        if probability > 0:
            entropy -= probability * np.log2(probability)
    return float(entropy)


def chi_square_test(bits: str):
    """Compare observed zero/one counts with an expected 50/50 split."""
    zeros, ones = bits.count("0"), bits.count("1")
    if zeros + ones == 0:
        return float("nan"), float("nan")
    observed = [zeros, ones]
    expected = [(zeros + ones) / 2, (zeros + ones) / 2]
    statistic, p_value = chisquare(observed, f_exp=expected)
    return float(statistic), float(p_value)


def runs_test(bits: str):
    """Wald-Wolfowitz runs test using a normal approximation and correction."""
    n0, n1 = bits.count("0"), bits.count("1")
    n = n0 + n1
    if n < 2 or n0 == 0 or n1 == 0:
        return 0, 0.0
    runs = 1 + sum(bits[i] != bits[i - 1] for i in range(1, n))
    mean_runs = 1 + (2 * n0 * n1 / n)
    variance = 2 * n0 * n1 * (2 * n0 * n1 - n) / (n**2 * (n - 1))
    if variance <= 0:
        return runs, 0.0
    z = (abs(runs - mean_runs) - 0.5) / np.sqrt(variance)
    p_value = 2 * norm.sf(abs(z))
    return int(runs), float(p_value)


def analyze_randomness(name: str, bits: str) -> dict:
    """Print and return selected statistical summaries."""
    if not bits:
        print(f"{name}: no bits available")
        return {}
    entropy = calculate_entropy(bits)
    chi, chi_p = chi_square_test(bits)
    runs, runs_p = runs_test(bits)
    summary = {
        "name": name,
        "total_bits": len(bits),
        "zeros": bits.count("0"),
        "ones": bits.count("1"),
        "entropy": entropy,
        "chi_square": chi,
        "chi_square_p_value": chi_p,
        "runs": runs,
        "runs_p_value": runs_p,
        "result": "PASS" if chi_p > 0.05 and runs_p > 0.05 else "CHECK",
    }
    print(f"\n{name}\n{'-' * 40}")
    for key, value in summary.items():
        if isinstance(value, float):
            print(f"{key}: {value:.5f}")
        else:
            print(f"{key}: {value}")
    print("Note: PASS means these selected tests found no significant issue; it does not prove true randomness.")
    return summary


def plot_comparison(quantum_bits: str, classical_bits: str,
                    output_file: str = "quantum_vs_classical.png") -> None:
    """Save and display a grouped bar chart of zero/one frequencies."""
    labels = ["0", "1"]
    quantum_counts = [quantum_bits.count("0"), quantum_bits.count("1")]
    classical_counts = [classical_bits.count("0"), classical_bits.count("1")]
    x = np.arange(2)
    width = 0.35
    plt.figure(figsize=(7, 4))
    plt.bar(x - width / 2, quantum_counts, width, label="Quantum simulator")
    plt.bar(x + width / 2, classical_counts, width, label="Classical PRNG")
    plt.xticks(x, labels)
    plt.xlabel("Binary value")
    plt.ylabel("Frequency")
    plt.title("Quantum vs Classical Randomness")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_file, dpi=150)
    print(f"Graph saved to: {output_file}")
    plt.close()


def generate_noisy_bits(shots: int = 4096, num_qubits: int = 8) -> str:
    """Simulate asymmetric readout error (0->1: 1%, 1->0: 10%)."""
    noise_model = NoiseModel()
    readout_error = ReadoutError([[0.99, 0.01], [0.10, 0.90]])
    noise_model.add_all_qubit_readout_error(readout_error)
    simulator = AerSimulator(noise_model=noise_model)
    return _measure_bits(shots, num_qubits, simulator)


def von_neumann_extractor(bits: str) -> str:
    """Keep 01 as 0 and 10 as 1; discard 00 and 11."""
    extracted = []
    for i in range(0, len(bits) - 1, 2):
        pair = bits[i:i + 2]
        if pair == "01":
            extracted.append("0")
        elif pair == "10":
            extracted.append("1")
    return "".join(extracted)


def generate_random_integer(bits: str, minimum: int, maximum: int):
    """Generate an integer in [minimum, maximum] using rejection sampling."""
    if minimum > maximum:
        raise ValueError("minimum must not exceed maximum")
    if not bits or any(bit not in "01" for bit in bits):
        return None
    span = maximum - minimum + 1
    required = max(1, (span - 1).bit_length())
    for i in range(0, len(bits) - required + 1, required):
        candidate = int(bits[i:i + required], 2)
        if candidate < span:
            return minimum + candidate
    return None


def generate_hex_token(bits: str, length: int = 16):
    """Convert a bitstream prefix to a demonstration hexadecimal string."""
    if length < 1:
        raise ValueError("length must be at least 1")
    required = length * 4
    if len(bits) < required:
        return None
    return format(int(bits[:required], 2), f"0{length}x")


def main() -> None:
    shots, num_qubits = 4096, 8
    print("QRNG with Statistical Analysis")
    print("Project level: Intermediate | Domain: Quantum Information and Cryptography")
    print(f"Running {shots} shots with {num_qubits} qubits...\n")

    circuit = create_qrng_circuit(num_qubits)
    print("Quantum circuit:")
    print(circuit.draw())

    quantum_bits = generate_quantum_bits(shots, num_qubits)
    classical_bits = generate_classical_bits(len(quantum_bits))
    print("\nFirst 100 quantum bits:", quantum_bits[:100])
    print("Total quantum bits:", len(quantum_bits))
    print("First 100 classical bits:", classical_bits[:100])

    analyze_randomness("Quantum stream", quantum_bits)
    analyze_randomness("Classical stream", classical_bits)
    plot_comparison(quantum_bits, classical_bits)

    noisy_bits = generate_noisy_bits(shots, num_qubits)
    analyze_randomness("Noisy quantum stream", noisy_bits)
    debiased_bits = von_neumann_extractor(noisy_bits)
    print("\nExtracted bits:", len(debiased_bits))
    if len(debiased_bits) > 1:
        analyze_randomness("Debiased stream", debiased_bits)
    else:
        print("Not enough bits were extracted for testing.")

    print("\nRandom dice result:", generate_random_integer(quantum_bits, 1, 6))
    print("Demo hexadecimal token:", generate_hex_token(quantum_bits, 16))
    print("\nIMPORTANT: Simulator output is not genuine physical quantum entropy and must not be used as a production cryptographic key.")


if __name__ == "__main__":
    main()
