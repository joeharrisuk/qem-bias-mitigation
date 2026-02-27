"""
Sanity checks between application and benchmarking circuits to run before submission to hardware.
Failure of any check raises a ValueError.
"""

import numpy as np
import networkx as nx

def num_x_gates(circuit):
    """Count the number of X gates in a circuit"""
    count = 0
    count_ops = circuit.count_ops()
    if 'x' in count_ops:
        count += count_ops['x']
    return count

def num_sx_gates(circuit):
    """Count the number of SX gates in a circuit"""
    count = 0
    count_ops = circuit.count_ops()
    if 'sx' in count_ops:
        count += count_ops['sx']
    return count

def num_x_plus_sx_gates(circuit):
    """Count the number of X and SX gates in a circuit"""
    return num_x_gates(circuit) + num_sx_gates(circuit)

def num_cz_gates(circuit):
    """Count the number of CZ gates in a circuit"""
    count = 0
    count_ops = circuit.count_ops()
    if 'cz' in count_ops:
        count += count_ops['cz']
    return count


def qubits_in_use(circuit):
    """Return the set of qubits used in a circuit, excluding barriers and delays"""
    qubits_in_use = []
    for gate in circuit.data:
        if gate.operation.name not in ['barrier', 'delay']:
            gate_qubits = [circuit.find_bit(q).index for q in gate.qubits]
            for q in gate_qubits:
                if q not in qubits_in_use:
                    qubits_in_use.append(q)

    return qubits_in_use

def check_circuit_pair_x(circuit1, circuit2):
    """Check two circuits for consistency in X gate counts"""

    x_count1 = num_x_gates(circuit1)
    x_count2 = num_x_gates(circuit2)

    if x_count1 != x_count2:
        raise ValueError("Circuits have different numbers of X gates")
    
    return True

def check_circuit_pair_sx(circuit1, circuit2):
    """Check two circuits for consistency in X gate counts"""

    sx_count1 = num_sx_gates(circuit1)
    sx_count2 = num_sx_gates(circuit2)

    if sx_count1 != sx_count2:
        raise ValueError("Circuits have different numbers of SX gates")
    
    return True


def check_circuit_pair_x_sx(circuit1, circuit2):
    """Check two circuits for consistency in X + SX gate counts"""

    x_sx_count1 = num_x_plus_sx_gates(circuit1)
    x_sx_count2 = num_x_plus_sx_gates(circuit2)

    if x_sx_count1 != x_sx_count2:
        raise ValueError("Circuits have different numbers of X + SX gates.")

    return True


def check_circuit_list_cz_gate_counts(circuit_list):
    """Check a list of circuits for consistency in CZ gate counts"""

    if len(circuit_list) < 2:
        raise ValueError("Circuit list must contain at least two circuits for comparison.")

    reference_cz_count = num_cz_gates(circuit_list[0])
    for i, circuit in enumerate(circuit_list[1:], start=1):
        current_cz_count = num_cz_gates(circuit)
        if current_cz_count != reference_cz_count:
            raise ValueError(f"Circuit {i} has a different number of CZ gates than the reference circuit.")

    return True


def check_active_qubits(circuit_list):
    """Check a list of circuits for consistency in active qubit usage"""

    if len(circuit_list) < 2:
        raise ValueError("Circuit list must contain at least two circuits for comparison.")

    reference_qubits = sorted(qubits_in_use(circuit_list[0]))
    for i, circuit in enumerate(circuit_list[1:], start=1):
        current_qubits = sorted(qubits_in_use(circuit))
        if current_qubits != reference_qubits:
            raise ValueError(f"Circuit {i} uses different qubits than the reference circuit.")
        
    return True


def get_transpiled_indices( qc_t ):
    """
    Gets the actual final layout of the circuit on the physical qubits.

    Parameters
    ----------
    trans_circ : qiskit.circuit.quantumcircuit.QuantumCircuit
        Transpiled quantum circuit

    Returns
    -------
    qubit_indices : np.ndarray
        Final layout of virtual qubits as the index of the array to physical qubits as entry of array

    """

    measurements = qc_t.get_instructions("measure")
    qubits = np.array([qc_t.qregs[0].index(m.qubits[0]) for m in measurements])
    clbit_indices = np.array([qc_t.cregs[0].index(m.clbits[0]) for m in measurements])
    clbits = [qc_t.clbits[i] for i in clbit_indices]
    argsort = np.argsort(clbit_indices)
    clbit_indices = np.sort(clbit_indices)
    qubit_indices = qubits[argsort]
    qubits = [qc_t.qregs[0][qi] for i,qi in enumerate(qubit_indices)]
    return np.array(qubit_indices)


def check_transpiled_indices( trans_circ, trans_calibration_circs, **kwargs ):
    """
    Checks that calibration circuit layouts match transpiled circuit layouts.
    """
    calibration_layouts = [ get_transpiled_indices( circ ) for circ in trans_calibration_circs ]
    
    for circ in calibration_layouts:
        if( not all(get_transpiled_indices( trans_circ ) == circ )):
            raise ValueError("Trex Circuit, index "+str(circ)+" has incompatible calibration layout!")
    
    return True


def check_active_qubits_1D_chain(circuit, coupling_map):
    """
    Check that the active qubits in the circuit form a connected 1D chain in the coupling map.

    Parameters
    ----------
    circuit : qiskit.circuit.quantumcircuit.QuantumCircuit
        Quantum circuit to check
    coupling_map : list of tuple
        Coupling map of the backend as a list of connected qubit pairs

    Returns
    -------
    bool
        True if the active qubits form a connected 1D chain
    """
    active_qubits = qubits_in_use(circuit)
    subgraph_edges = [edge for edge in coupling_map if edge[0] in active_qubits and edge[1] in active_qubits]

    # Create a graph from the subgraph edges
    G = nx.Graph()
    G.add_edges_from(subgraph_edges)

    # Check if the subgraph is connected and has exactly len(active_qubits) - 1 edges
    is_connected = nx.is_connected(G)
    correct_edge_count = G.number_of_edges() == len(active_qubits) - 1

    if not is_connected or not correct_edge_count:
        raise ValueError("Active qubits do not form a connected 1D chain in the coupling map.") 

    return True


def check_bm_circuit(app_circuit, bm_circuit):
    """
    Runs checks on a single application/benchmarking circuit pair to ensure consistency before submission to hardware.
    - Checks both circuits have same gates in same places, with SX -> X substitutions for the benchmarking circuit.
    - Assumes order of gates in circuit.data is the same.
    """

    num_app_gates = len(app_circuit)
    num_bm_gates = len(bm_circuit)

    # Check same number of gates
    if num_app_gates != num_bm_gates:
        raise ValueError("Application and benchmarking circuits have different numbers of gates.")
    
    for i in range(num_app_gates):
        app_gate = app_circuit[i]
        bm_gate = bm_circuit[i]

        # Check non-SX gates are the same
        if app_gate.operation.name != 'sx':
            if app_gate != bm_gate:
                print(app_gate)
                print(bm_gate)
                raise ValueError(f"Gate {i} differs between application and benchmarking circuits.")

        # Check SX gates are replaced by X gates on the same qubits
        if app_gate.operation.name == 'sx':
            if bm_gate.operation.name != 'x':
                print(app_gate)
                print(bm_gate)
                raise ValueError(f"Gate {i} differs between application and benchmarking circuits.")
            if app_gate.qubits != bm_gate.qubits:
                print(app_gate)
                print(bm_gate)
                raise ValueError(f"Gate {i} qubits differ between application and benchmarking circuits.")

    return True


def check_ibm_circuit_list(circuit_list, settings):
    """
    Runs checks on an alternating list of IBM-transpiled application and benchmarking circuits
    (16*[app,bm] pairs at ZNE levels 1,3,5) to ensure consistency before submission to hardware.
    - Checks all circuits in list have same active qubits.
    - Checks all circuits at same ZNE level have same CZ gate counts.
    - Checks each application/benchmarking circuit pair (with same PT instance) have same X/SX gate counts.
    - Checks each application/benchmarking circuit pair are consistent with SX -> X substitutions.
    - Checks each circuit has the same final layout.
    - Checks each circuit has the same active qubits.
    - If ki circuit, checks the layout forms a connected 1D chain on the device coupling map.
    """
    device_coupling_map = list(settings.backend.coupling_map)

    if len(circuit_list) % 2 != 0:
        raise ValueError("Circuit list must contain an even number of circuits for application/benchmarking pairs.")

    ncirc = settings.ncirc

    if settings.zne or settings.bnzne:

        zne_1_circuits = circuit_list[0:2*ncirc]
        zne_3_circuits = circuit_list[2*ncirc:4*ncirc]
        zne_5_circuits = circuit_list[4*ncirc:6*ncirc]
        check_circuit_list_cz_gate_counts(zne_1_circuits)
        check_circuit_list_cz_gate_counts(zne_3_circuits)
        check_circuit_list_cz_gate_counts(zne_5_circuits)

        if settings.izne:
            izne_1_circuits = circuit_list[6*ncirc:8*ncirc]
            izne_3_circuits = circuit_list[8*ncirc:10*ncirc]
            izne_5_circuits = circuit_list[10*ncirc:12*ncirc]
            check_circuit_list_cz_gate_counts(izne_1_circuits)
            check_circuit_list_cz_gate_counts(izne_3_circuits)
            check_circuit_list_cz_gate_counts(izne_5_circuits)

    app_circuits = circuit_list[0::2]
    bench_circuits = circuit_list[1::2]
    for i in range(len(app_circuits)):
        check_circuit_pair_x_sx(app_circuits[i], bench_circuits[i])
        check_bm_circuit(app_circuits[i], bench_circuits[i])

    check_transpiled_indices(circuit_list[0], circuit_list)
    check_active_qubits(circuit_list)

    if settings.app_name == 'ki':
        check_active_qubits_1D_chain(circuit_list[0], device_coupling_map)

    return True


def check_entangling_circuit_list(circuit_list, settings):
    """
    Runs check on list of alternating app and bm circs, assuming entangling bm design
    - Checks all qubits at same ZNE level have same number of CZ gates
    - Checks all pais have same number of SX gates
    - Checks all pairs have same circuit layout
    - Checks all pairs have same active qubits
    - If KI, checks that active qubits form a 1D chain
    """
    ncirc = settings.ncirc

    if settings.zne or settings.bnzne:

        zne_1_circuits = circuit_list[0:2*ncirc]
        zne_3_circuits = circuit_list[2*ncirc:4*ncirc]
        zne_5_circuits = circuit_list[4*ncirc:6*ncirc]
        check_circuit_list_cz_gate_counts(zne_1_circuits)
        check_circuit_list_cz_gate_counts(zne_3_circuits)
        check_circuit_list_cz_gate_counts(zne_5_circuits)

        if settings.izne:
            izne_1_circuits = circuit_list[6*ncirc:8*ncirc]
            izne_3_circuits = circuit_list[8*ncirc:10*ncirc]
            izne_5_circuits = circuit_list[10*ncirc:12*ncirc]
            check_circuit_list_cz_gate_counts(izne_1_circuits)
            check_circuit_list_cz_gate_counts(izne_3_circuits)
            check_circuit_list_cz_gate_counts(izne_5_circuits)

    app_circuits = circuit_list[0::2]
    bench_circuits = circuit_list[1::2]
    for i in range(len(app_circuits)):
        check_circuit_pair_sx(app_circuits[i], bench_circuits[i])

    check_transpiled_indices(circuit_list[0], circuit_list)
    check_active_qubits(circuit_list)

    if settings.app_name == 'ki':
        device_coupling_map = list(settings.backend.coupling_map)
        check_active_qubits_1D_chain(circuit_list[0], device_coupling_map)

    return True

def check_pauli_circuit_list(circuit_list, settings):
    """
    Runs check on list on app and bm circs, grouped by ZNE level, assuming Pauli rots bm design
    - Checks all qubits at same ZNE level have same number of CZ gates
    - Checks all pairs have same circuit layout
    - Checks all pairs have same active qubits
    - If KI, checks that active qubits form a 1D chain
    """

    ncirc = settings.ncirc
    nbms = settings.num_bm_circs

    if settings.zne or settings.bnzne:

        zne_1_circuits = circuit_list[0:(1+nbms)*ncirc]
        zne_3_circuits = circuit_list[(1+nbms)*ncirc:2*(1+nbms)*ncirc]
        zne_5_circuits = circuit_list[2*(1+nbms)*ncirc:3*(1+nbms)*ncirc]
        check_circuit_list_cz_gate_counts(zne_1_circuits)
        check_circuit_list_cz_gate_counts(zne_3_circuits)
        check_circuit_list_cz_gate_counts(zne_5_circuits)

        if settings.izne:
            izne_1_circuits = circuit_list[3*(1+nbms)*ncirc:4*(1+nbms)*ncirc]
            izne_3_circuits = circuit_list[4*(1+nbms)*ncirc:5*(1+nbms)*ncirc]
            izne_5_circuits = circuit_list[5*(1+nbms)*ncirc:6*(1+nbms)*ncirc]
            check_circuit_list_cz_gate_counts(izne_1_circuits)
            check_circuit_list_cz_gate_counts(izne_3_circuits)
            check_circuit_list_cz_gate_counts(izne_5_circuits)

    check_transpiled_indices(circuit_list[0], circuit_list)
    check_active_qubits(circuit_list)

    if settings.app_name == 'ki':
        device_coupling_map = list(settings.backend.coupling_map)
        check_active_qubits_1D_chain(circuit_list[0], device_coupling_map)


    return True

def check_circuit_list(circuit_list, settings):
    """ Run sanity checks on circuit list, with different checks depending on the type of benchmarking circuits being produced."""
    if settings.trex:
        circuit_list = circuit_list[settings.ncirc:]

    if settings.bm_type == 'ibm':
        check_ibm_circuit_list(circuit_list, settings)
    elif settings.bm_type == 'entangling':
        check_entangling_circuit_list(circuit_list, settings)
    elif settings.bm_type == 'pauli':
        check_pauli_circuit_list(circuit_list, settings)
    else:
        raise ValueError('bm_type ' + str(settings.bm_type) + ' not supported')
    
    
    return True

