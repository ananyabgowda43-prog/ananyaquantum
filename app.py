import random
import numpy as np
import matplotlib.pyplot as plt
import streamlit as st

from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator
from qiskit_aer.noise import NoiseModel, ReadoutError
from scipy.stats import chisquare, norm


st.set_page_config(
    page_title="QRNG | Quantum Random Number Generator",
    page_icon="⚛️",
    layout="wide"
)


def create_qrng_circuit(num_qubits: int = 8) -> QuantumCircuit:
    """Create an n-qubit circuit with Hadamard gates and measurements."""
    circuit = QuantumCircuit(num_qubits, num_qubits)
    for qubit in range(num_qubits):
        circuit.h(qubit)
    circuit.measure(range(num_qubits), range(num_qubits))
    return circuit


def generate_quantum_bits(shots: int, num_qubits: int) -> str:
    """Generate a simulator-based bitstream from repeated circuit measurements."""
    simulator = AerSimulator()
    circuit = create_qrng_circuit(num_qubits)
    compiled = transpile(circuit, simulator)
    result = simulator.run(compiled, shots=shots, memory=True).result()
    measurements = result.get_memory()
    return "".join(
        bit
        for measurement in measurements
        for bit in measurement.replace(" ", "")
    )


def generate_noisy_bits(shots: int, num_qubits: int) -> str:
    """Generate bits with the project's asymmetric readout-error model."""
    noise_model = NoiseModel()
    readout_error = ReadoutError([
        [0.99, 0.01],
        [0.10, 0.90]
    ])
    noise_model.add_all_qubit_readout_error(readout_error)
    simulator = AerSimulator(noise_model=noise_model)
    circuit = create_qrng_circuit(num_qubits)
    compiled = transpile(circuit, simulator)
    result = simulator.run(compiled, shots=shots, memory=True).result()
    measurements = result.get_memory()
    return "".join(
        bit
        for measurement in measurements
        for bit in measurement.replace(" ", "")
    )


def generate_classical_bits(length: int) -> str:
    return "".join(str(random.randint(0, 1)) for _ in range(length))


def calculate_entropy(bits: str) -> float:
    if not bits:
        return 0.0
    total = len(bits)
    probabilities = [bits.count("0") / total, bits.count("1") / total]
    entropy = 0.0
    for probability in probabilities:
        if probability > 0:
            entropy -= probability * np.log2(probability)
    return float(entropy)


def chi_square_test(bits: str):
    zeros, ones = bits.count("0"), bits.count("1")
    if zeros + ones == 0:
        return float("nan"), float("nan")
    observed = [zeros, ones]
    expected = [(zeros + ones) / 2, (zeros + ones) / 2]
    result = chisquare(observed, f_exp=expected)
    return float(result.statistic), float(result.pvalue)


def runs_test(bits: str):
    n0, n1 = bits.count("0"), bits.count("1")
    n = n0 + n1
    if n < 2 or n0 == 0 or n1 == 0:
        return 0, 0.0

    runs = 1 + sum(bits[i] != bits[i - 1] for i in range(1, n))
    mean_runs = 1 + (2 * n0 * n1 / n)
    variance = (
        2 * n0 * n1 * (2 * n0 * n1 - n)
        / (n**2 * (n - 1))
    )
    if variance <= 0:
        return runs, 0.0

    z = max(0.0, abs(runs - mean_runs) - 0.5) / np.sqrt(variance)
    return runs, float(2 * norm.sf(z))


def von_neumann_extractor(bits: str) -> str:
    extracted = []
    for index in range(0, len(bits) - 1, 2):
        pair = bits[index:index + 2]
        if pair == "01":
            extracted.append("0")
        elif pair == "10":
            extracted.append("1")
    return "".join(extracted)


def generate_random_integer(bits: str, minimum: int, maximum: int):
    if minimum > maximum:
        raise ValueError("Minimum must not exceed maximum.")
    span = maximum - minimum + 1
    required = max(1, (span - 1).bit_length())
    for index in range(0, len(bits) - required + 1, required):
        candidate = int(bits[index:index + required], 2)
        if candidate < span:
            return minimum + candidate
    return None


def metrics(bits: str):
    chi_stat, chi_p = chi_square_test(bits)
    runs, runs_p = runs_test(bits)
    return {
        "bits": len(bits),
        "zeros": bits.count("0"),
        "ones": bits.count("1"),
        "entropy": calculate_entropy(bits),
        "chi_stat": chi_stat,
        "chi_p": chi_p,
        "runs": runs,
        "runs_p": runs_p,
    }


def show_metrics(title: str, bits: str):
    result = metrics(bits)
    st.subheader(title)
    c1, c2, c3 = st.columns(3)
    c1.metric("Total bits", f"{result['bits']:,}")
    c2.metric("Zeros", f"{result['zeros']:,}")
    c3.metric("Ones", f"{result['ones']:,}")

    c4, c5, c6 = st.columns(3)
    c4.metric("Shannon entropy", f"{result['entropy']:.5f} bits")
    c5.metric("Chi-square p-value", f"{result['chi_p']:.5f}")
    c6.metric("Runs-test p-value", f"{result['runs_p']:.5f}")

    if result["chi_p"] > 0.05 and result["runs_p"] > 0.05:
        st.success("PASS: These selected tests did not detect a significant issue.")
    else:
        st.warning("FLAG: At least one selected test detected a possible issue.")

    st.caption(
        "A PASS is not proof of true randomness, independence, unpredictability, "
        "or cryptographic security."
    )


st.title("⚛️ Quantum Random Number Generator")
st.caption("QRNG with Statistical Analysis | Python · Qiskit · Qiskit Aer")
st.info(
    "Educational simulation only: this app uses a classical simulator to model "
    "quantum-circuit measurements. It does not obtain genuine physical quantum entropy."
)

with st.sidebar:
    st.header("Experiment settings")
    num_qubits = st.slider("Number of qubits", min_value=2, max_value=16, value=8)
    shots = st.select_slider(
        "Number of shots",
        options=[256, 512, 1024, 2048, 4096, 8192],
        value=4096
    )
    st.caption(f"Expected measured bits: {num_qubits * shots:,}")
    run_button = st.button("Generate and analyse", type="primary", use_container_width=True)

if run_button:
    with st.spinner("Running Qiskit Aer simulation and statistical tests..."):
        try:
            quantum_bits = generate_quantum_bits(shots, num_qubits)
            classical_bits = generate_classical_bits(len(quantum_bits))
            noisy_bits = generate_noisy_bits(shots, num_qubits)
            debiased_bits = von_neumann_extractor(noisy_bits)
        except Exception as error:
            st.error(f"Could not run the simulation: {error}")
            st.info(
                "Check that the packages in requirements.txt are installed. "
                "On Windows, try installing them in the same Python environment "
                "used to launch Streamlit."
            )
            st.stop()

    st.session_state["qrng_results"] = {
        "quantum": quantum_bits,
        "classical": classical_bits,
        "noisy": noisy_bits,
        "debiased": debiased_bits,
        "qubits": num_qubits,
        "shots": shots,
    }

if "qrng_results" not in st.session_state:
    st.markdown("### Welcome")
    st.write(
        "Choose the experiment settings in the sidebar, then select "
        "**Generate and analyse** to create the quantum-simulator bitstream "
        "and compare it with a classical pseudo-random stream."
    )
    st.markdown("#### Included analyses")
    st.markdown(
        "- Hadamard-gate quantum circuit and measurement\n"
        "- Classical pseudo-random comparison\n"
        "- Shannon entropy\n"
        "- Pearson chi-square frequency test\n"
        "- Wald-Wolfowitz runs test (normal approximation)\n"
        "- Asymmetric readout-noise simulation\n"
        "- Von Neumann pair extractor\n"
        "- Bounded integer generation by rejection sampling"
    )
else:
    data = st.session_state["qrng_results"]
    quantum_bits = data["quantum"]
    classical_bits = data["classical"]
    noisy_bits = data["noisy"]
    debiased_bits = data["debiased"]

    st.success(
        f"Experiment complete: {data['shots']:,} shots × "
        f"{data['qubits']} qubits = {len(quantum_bits):,} measured bits."
    )

    tab1, tab2, tab3, tab4 = st.tabs([
        "Comparison", "Noise & debiasing", "Random outputs", "Circuit & bitstream"
    ])

    with tab1:
        left, right = st.columns(2)
        with left:
            show_metrics("Quantum simulator stream", quantum_bits)
        with right:
            show_metrics("Classical pseudo-random stream", classical_bits)

        q_counts = [quantum_bits.count("0"), quantum_bits.count("1")]
        c_counts = [classical_bits.count("0"), classical_bits.count("1")]
        x = np.arange(2)
        width = 0.35

        fig, ax = plt.subplots(figsize=(8, 4))
        ax.bar(x - width / 2, q_counts, width, label="Quantum simulator")
        ax.bar(x + width / 2, c_counts, width, label="Classical")
        ax.set_xticks(x, ["0", "1"])
        ax.set_xlabel("Binary value")
        ax.set_ylabel("Frequency")
        ax.set_title("Quantum simulator vs classical bit frequencies")
        ax.legend()
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with tab2:
        show_metrics("Noisy quantum simulator stream", noisy_bits)
        st.write(f"Von Neumann extractor output length: **{len(debiased_bits):,} bits**")
        if len(debiased_bits) >= 2:
            show_metrics("Debiased stream", debiased_bits)
        else:
            st.warning("Not enough bits were extracted for statistical testing.")
        st.caption(
            "The Von Neumann extractor reduces static bias only under assumptions "
            "such as independent input bits with a stable bias. It does not remove "
            "arbitrary correlations or certify security."
        )

    with tab3:
        minimum, maximum = st.columns(2)
        with minimum:
            min_value = st.number_input("Minimum integer", value=1, step=1)
        with maximum:
            max_value = st.number_input("Maximum integer", value=6, step=1)
        if st.button("Generate bounded integer"):
            if min_value > max_value:
                st.error("Minimum must not exceed maximum.")
            else:
                value = generate_random_integer(
                    quantum_bits, int(min_value), int(max_value)
                )
                if value is None:
                    st.warning("The bitstream did not contain a valid candidate. Generate a new stream.")
                else:
                    st.metric("Generated integer", value)

        st.warning(
            "Do not use simulator-generated bits or the demonstration integer "
            "as production cryptographic material."
        )

    with tab4:
        circuit = create_qrng_circuit(data["qubits"])
        st.code(str(circuit.draw(output="text")), language="text")
        st.write("First 128 quantum-simulator bits:")
        st.code(quantum_bits[:128] or "(empty)")
        st.write("First 128 classical bits:")
        st.code(classical_bits[:128] or "(empty)")

        st.download_button(
            "Download quantum bitstream",
            data=quantum_bits,
            file_name="quantum_simulator_bits.txt",
            mime="text/plain"
        )
        st.download_button(
            "Download classical bitstream",
            data=classical_bits,
            file_name="classical_bits.txt",
            mime="text/plain"
        )

st.divider()
st.caption(
    "Project note: Statistical tests can identify selected deviations, but passing "
    "them does not prove randomness. A real QRNG requires a physical quantum entropy source "
    "and an appropriate entropy assessment."
)
