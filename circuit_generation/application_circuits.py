"""
Functions to generate the application circuits depending on QEM method:
- As lists of Pauli strings if using hardware-agnostic method for BM circs (currently supported: KI and HB methods)
- As Qiskit QuantumCircuits transpiled in [cz, rz, sx, x] basis if using hardware-specific method for BM circs (KI)
- As a pair of forward/backward evolutions if using entangling method for BM circs (KI)
"""

from qiskit import QuantumCircuit, transpile
from .helper_functions import transpiled_rx
import numpy as np
pi = np.pi

def application_circuit(bm_type, app_name, *args):
    """
    Generate the application circuit for arbitrary benchmark type and application name
    """
    if bm_type == 'pauli':
        return application_circuit_pauli_strings(app_name, *args)
    elif bm_type == 'ibm':
        return application_circuit_ibm_transpilation(app_name, *args)
    elif bm_type == 'entangling':
        return application_circuit_entangling(app_name, *args)
    else:
        raise ValueError(f"Unknown benchmarking type: {bm_type}")

def application_circuit_pauli_strings(app_name, *args):
    """
    Generate the application circuit for the Pauli benchmark type
    """
    if app_name == 'ki':
        return ki_circ_pauli_rot_list(*args)
    elif app_name == 'hb':
        return hb_circ_pauli_rot_list(*args)
    else:
        raise ValueError(f"Unknown application circuit name: {app_name}")

def application_circuit_ibm_transpilation(app_name, *args):
    """
    Generate application circuit for the IBM-optimized benchmark type
    """
    if app_name == 'ki':
        return ki_circuit_ibm_transpilation(*args)
    else:
        raise ValueError(f"Unknown application circuit name: {app_name}")
    
def application_circuit_entangling(app_name, *args):
    """
    Generate application circuit for the entangled benchmark type
    """
    if app_name == 'ki':
        return ki_circuit_with_inverse(*args)

def ki_circuit_ibm_transpilation(num_qubits, num_trotter_layers, theta_x, theta_zz):
    """
    Generate a kicked Ising circuit transpiled to the IBM gate set ([CZ, Rz(theta), SX, X])
    given number of qubits, number of Trotter layers and rotation angles
    """
    qc = QuantumCircuit(num_qubits)
    for layer in range(num_trotter_layers):
        for i in range(num_qubits):
            qc.rx(theta_x, i)
        if num_qubits%2 == 0:
            for i in range(0,num_qubits,2):
                qc.rzz(theta_zz, i, i+1)
            for i in range(1,num_qubits-1,2):
                qc.rzz(theta_zz, i, i+1)
        else:
            for i in range(0,num_qubits-1,2):
                qc.rzz(theta_zz, i, i+1)
            for i in range(1,num_qubits,2):
                qc.rzz(theta_zz, i, i+1)
                
    return transpile(qc, basis_gates=['cz','rz','sx','x'])


def ki_circ_pauli_rot_list(num_qubits, num_layers, theta_x, theta_zz, qubits_to_correct):
    """
    Generate kicked Ising circuit in terms of a list of Pauli rotations. Each list element
    takes the form [Pauli string, list of qubits, angle]
    """
    nearest_neighbour_layers = [[], []] # 1D chain
    for i in range(0,num_qubits-1,2):
        nearest_neighbour_layers[0].append([i,i+1])
    for i in range(1, num_qubits-1, 2):
        nearest_neighbour_layers[1].append([i,i+1])

    gates_list = []

    for layer in range(num_layers):

        for q in range(num_qubits):
            gate = ['X', [q], theta_x]
            gates_list.append(gate)

        for nn_layer in nearest_neighbour_layers:
            
            for q0, q1 in nn_layer:
                gate = ['ZZ',[q0,q1],theta_zz]
                gates_list.append(gate)
            
    for q in qubits_to_correct:
        gates_list.append(['Z',[q],0])

    return gates_list


def hb_circ_pauli_rot_list(num_qubits, num_layers, theta_1, theta_2, qubits_to_correct):
    """
    Generate Heisenberg circuit in terms of a list of Pauli rotations. Each list element
    takes the form [Pauli string, list of qubits, angle] or ['barrier']
    """
    nearest_neighbour_layers = [[], []] # 1D chain
    for i in range(0,num_qubits-1,2):
        nearest_neighbour_layers[0].append([i,i+1])
    for i in range(1, num_qubits-1, 2):
        nearest_neighbour_layers[1].append([i,i+1])

    gates_list = []
    for layer in range(num_layers):
    
        for q in range(num_qubits):
            gate = ['X', [q], theta_1]
            gates_list.append(gate)
            gate = ['Z', [q], theta_1]
            gates_list.append(gate)
    
        gates_list.append(['barrier'])

        for P in ['XX','YY','ZZ']:
            for nn_layer in nearest_neighbour_layers:
        
                for q0, q1 in nn_layer:
                    
                    gate = [P,[q0,q1],theta_2]
                    gates_list.append(gate)
                
                gates_list.append(['barrier'])

            gates_list.append(['barrier'])
    
    for q in qubits_to_correct:
        gates_list.append(['Z',[q],0])
    
    return gates_list


def ki_circuit_with_inverse(num_qubits, num_layers, tx, tzz):
    """
    Generates a kicked Ising circuit and its inverse given the number of qubits, 
    number of Trotter layers and rotation angles for use with entangling benchmark type.
    The returned circuits are already compiled to the [CZ, Rz(theta), SX, X] gate set.
    The forward and backward evolutions should have consistent compilation.
    """

    # We currently ignore the case where the x rotations are SX gates, whose inverse requires X*SX
    if abs(tx) == pi/2:
        raise ValueError('tx = pi/2 not currently supported.')

    # Define pre-transpiled RX and RZZ gates to ensure consistency 

    rx = transpiled_rx(tx)
    rx_inv = transpiled_rx(-tx)

    rzz = QuantumCircuit(2)
    if tzz == pi/2:
        rzz.rz(pi/2,[0,1])
        rzz.cz(0,1)
    elif tzz == -pi/2:
        rzz.cz(0,1)
        rzz.rz(-pi/2, [0,1])
    else:
        rzz.rzz(tzz, 0, 1)
        rzz = transpile(rzz, basis_gates=['cz','sx','x','rz'])

    rzz_inv = rzz.inverse()
    rzz_inv = transpile(rzz_inv, basis_gates=['cz','sx','x','rz']) # Should only introduce Rz gates

    s1 = sum([rzz.count_ops()[x] for x in ['x','sx'] if x in rzz.count_ops()])
    s2 = sum([rzz_inv.count_ops()[x] for x in ['x','sx'] if x in rzz_inv.count_ops()])
    if s1 != s2:
        raise ValueError('Rzz(theta) and Rzz(-theta) have different numbers of X+SX gates.')

    # Build forward circuit
    forward = QuantumCircuit(num_qubits)
    for _ in range(num_layers):
        for i in range(num_qubits):
            forward.append(rx, [i])
        if num_qubits%2 == 0:
            for i in range(0,num_qubits,2):
                forward.append(rzz, [i, i+1])
            for i in range(1,num_qubits-1,2):
                forward.append(rzz, [i, i+1])
        else:
            for i in range(0,num_qubits-1,2):
                forward.append(rzz, [i, i+1])
            for i in range(1,num_qubits,2):
                forward.append(rzz, [i, i+1])
    forward = transpile(forward, basis_gates=['cz','sx','x','rz'], optimization_level=0)

    # Build backward circuit
    backward = QuantumCircuit(num_qubits)
    for _ in range(num_layers):
        if num_qubits%2 == 0:
            for i in range(1,num_qubits-1,2):
                backward.append(rzz_inv, [i, i+1])
            for i in range(0,num_qubits,2):
                backward.append(rzz_inv, [i, i+1])
        else:
            for i in range(1,num_qubits,2):
                backward.append(rzz_inv, [i, i+1])
            for i in range(0,num_qubits-1,2):
                backward.append(rzz_inv, [i, i+1])
        for i in range(num_qubits)[::-1]:
            backward.append(rx_inv, [i])
    backward = transpile(backward, basis_gates=['cz','sx','x','rz'], optimization_level=0)

    return forward, backward