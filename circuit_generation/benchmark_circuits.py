"""
Functions for generating a benchmark circuit from an application circuit, using one of the following methods:
- In terms of Pauli rotations
- Compiled to IBM hardware
- Entangling BM circuits for Trotterised application circuit
"""
import numpy as np
from random import shuffle
from .circuit_checks import get_transpiled_indices
from qiskit.circuit import CircuitInstruction

def bm_circuit_from_app(bm_type, *args):
    """
    Generate the benchmark circuit from application circuit, regardless of benchmark type
    """
    if bm_type == 'pauli':
        return bm_circuit_from_app_pauli_rots_list(*args)
    elif bm_type == 'ibm':
        return bm_from_app_IBM_transpiled(*args)
    elif bm_type == 'entangling':
        return bm_entangling(*args)
    else:
        raise ValueError(f"Unknown benchmarking type: {bm_type}")

def bm_circuit_from_app_pauli_rots_list(num_qubits, app_circuit_pauli_rots_list):
    """
    Generate benchmark circuit in terms of Pauli rotations from application circuit
    using algorithm from paper
    """

    rot_dict = {'X':{'X+':'X+','X-':'X-','Y+':'Z+','Y-':'Z-','Z+':'Y-','Z-':'Y+'},
            'Y':{'X+':'Z-','X-':'Z+','Y+':'Y+','Y-':'Y-','Z+':'X+','Z-':'X-'},
            'Z':{'X+':'Y+','X-':'Y-','Y+':'X-','Y-':'X+','Z+':'Z+','Z-':'Z-'}}

    num_app_gates = len(app_circuit_pauli_rots_list)

    state_dict = {q:'Z+' for q in range(num_qubits)}
    bm_gates_list = []

    for i in range(num_app_gates):
        app_gate = app_circuit_pauli_rots_list[i]
        if app_gate == 'barrier':
            bm_gates_list.append('barrier')
        else:
            P_app, qubits, theta = app_gate
            if len(P_app) == 1:
                q = qubits[0]
                Q = np.random.choice(['X','Y','Z'])
                bm_gates_list.append([Q, [q], theta])
                state_dict[q] = rot_dict[Q][state_dict[q]]
            elif len(P_app) == 2:
                shuffle(qubits)
                q0, q1 = qubits
                # Pick P0 such that q0 an eigenstate, pick P1 at random
                P0 = state_dict[q0][0]
                P1 = np.random.choice(['X','Y','Z'])
                P = P0 + P1
                # State q0 does not change; state q1 gets rotated in Bloch sphere
                if state_dict[q1][0] != P1:
                    if state_dict[q1][1] == '+':
                        state_dict[q1] = state_dict[q1][0] + '-'
                    else:
                        state_dict[q1] = state_dict[q1][0] + '+'

                bm_gates_list.append([P,[q0,q1], np.pi])
    
    return bm_gates_list

def bm_from_app_IBM_transpiled(app_qc):
    """
    Generate IBM-tailored benchmark circuit from application circuit by flipping SX gates
    to X gates. We add the expected classical output for each qubit as a flag in the metadata
    """
    
    layout = get_transpiled_indices(app_qc)

    num_qubits = app_qc.num_qubits
    bm_qc = app_qc.copy()
    bm_qc.data = []

    bm_flags = [0 for i in range(num_qubits)]
    for gate in app_qc:
        #print(gate)
        qubits = [app_qc.find_bit(q).index for q in gate.qubits]
        clbits = [app_qc.find_bit(c).index for c in gate.clbits]
        if gate.operation.name == 'sx':
            bm_qc.x(qubits[0])
            bm_flags[qubits[0]] = (bm_flags[qubits[0]] + 1) % 2
        elif gate.operation.name == 'x':
            bm_flags[qubits[0]] = (bm_flags[qubits[0]] + 1) % 2
            bm_qc.x(qubits[0])
        else:
            instr = CircuitInstruction(gate.operation, qubits=qubits, clbits=clbits)
            bm_qc.append(instr, qubits, clbits)

    bm_qc.metadata = app_qc.metadata.copy()
    bm_flags = ''.join([str(bm_flags[i]) for i in layout])
    bm_qc.metadata["benchmark_flags"] = bm_flags

    return bm_qc


def bm_entangling(forward_evolution, backward_evolution):
    """
    Takes in forward and backward evolutions and returns the entangling benchmark circuit
    B = (backward)*(forward) where the application circuit is A = (forward)*(forward)
    """
    qc = forward_evolution.copy
    qc.append(backward_evolution, [i for i in range(backward_evolution.num_qubits)])
    return qc