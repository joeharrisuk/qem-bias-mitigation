"""
Helper functions for circuit generation, transpilation, saving/loading, etc.
"""


from qiskit import QuantumCircuit, QuantumRegister, transpile
from qiskit.quantum_info import Pauli
from qiskit.circuit.library import HamiltonianGate
import numpy as np
pi = np.pi
from qiskit.qasm3 import dumps, loads
from ast import literal_eval

def get_transpiled_layout( trans_circ ):
    """
    Gets the actual final layout of the circuit on the physical qubits.

    Parameters
    ----------
    trans_circ : qiskit.circuit.quantumcircuit.QuantumCircuit
        Transpiled quantum circuit

    Returns
    -------
    layout : qiskit.transpiler.layout.Layout
        Final layout of virtual qubits to physical qubits

    """

    
    TranspiledLayout = trans_circ.layout
    if( TranspiledLayout != None):
        if TranspiledLayout.final_layout != None:
            layout = TranspiledLayout.final_layout
        else:
            return TranspiledLayout.initial_layout
    else:
        layout = None
    return layout

def get_transpiled_registers( trans_circ ):
    """
    Gets transpiled quantum registers from a transpiled QuantumCircuit.
    """
    layout = get_transpiled_layout( trans_circ )
    if layout == None: 
        registers = trans_circ.qregs
    else:
        registers = layout.get_registers()
        if len(registers) == 0:
            registers = trans_circ.qregs
    
    regs = []
    for reg in registers:
        regs += [ reg ]
    return regs


def connected_qubits(qubit, coupling_map):
    """
    Given a CouplingMap and qubit index, returns list of indices
    connected to that qubit.
    """
    coupling_map = list(coupling_map)
    connected_list = []
    for q1, q2 in coupling_map:
        if q1 == qubit:
            connected_list.append(q2)
        elif q2 == qubit:
            connected_list.append(q1)
    return connected_list


def gates_list_to_qc(num_qubits, gates_list):
    """
    Takes in a list of Pauli rotations [P, list of qubits, angle] and 
    generates a QuantumCircuit object. Can also have ['barrier'] for barriers.
    """
    qc = QuantumCircuit(num_qubits)
    for gate in gates_list:
        if gate[0] == 'barrier':
            qc.barrier()
        elif gate[0] == 'I':
            qc.rz(1e-9, gate[1][0])
        else:
            P, qubits, theta = gate
            U = HamiltonianGate(Pauli(P[::-1]),time=theta/2,label='R'+P.lower())
            qc.append(U, qubits)
    return qc


def single_qubit_pauli_rotation_in_generic_form(P, theta):
    """
    Generates a single-qubit Pauli rotation for IBM hardware
    in the generic form discussed in Appendix of paper. Returns
    as a QuantumCircuit object
    """

    # Transpile circuit normally
    qc_trans = QuantumCircuit(1)
    qc_trans.append(HamiltonianGate(Pauli(P), time=theta/2),[0])
    qc_trans = transpile(qc_trans, basis_gates=['cz', 'id', 'rz', 'sx', 'x'])

    # Count how many X rotation gates
    gate_counts = qc_trans.count_ops()
    if 'sx' not in gate_counts:
        gate_counts['sx'] = 0
    if 'x' not in gate_counts:
        gate_counts['x'] = 0
    num_rx_gates = sum([gate_counts[x] for x in ['sx','x']])

    # Figure out how many additional gates to add
    if num_rx_gates == 0:
        gates_to_add = ['x','x','x','x']
    elif num_rx_gates == 1:
        gates_to_add = ['x','sx','sx']
    elif num_rx_gates == 2:
        gates_to_add = ['x','x']
    else:
        raise ValueError('There were ' + str(num_rx_gates) + ' in the transpiled circuit.')
    
    # Add new gates at end of transpiled circuit
    for gate in gates_to_add:
        if gate == 'x':
            qc_trans.x(0)
        else:
            qc_trans.sx(0)
  
    return qc_trans


def calc_qubit_depths_without_rz(qc):
    """
    Calculates the depth of a QuantumCircuit ignoring Rz gates
    """
    qubit_depths = {q:0 for q in range(qc.num_qubits)}

    for gate in qc:
        if gate.operation.name in ['sx','x','cz']:
            qubits = [qc.find_bit(q).index for q in gate.qubits]
            for q in qubits:
                qubit_depths[q] += 1

    return qubit_depths


def two_qubit_pauli_rotation_zero_czs_in_generic_form(qc_trans):
    """
    Generates a two-qubit Pauli rotation in generic form for IBM hardware
    for the case where the rotation is separable into two single-qubit gates.
    Returns QuantumCircuit.
    """
    if qc_trans.num_qubits != 2:
        raise ValueError('Input is not a 2-qubit circuit')

    num_gates = {0:0, 1:0}
    for gate in qc_trans:
        if gate.operation.name in ['x','sx']:
            qubit = [qc_trans.find_bit(q).index for q in gate.qubits][0]
            num_gates[qubit] += 1

    qc_fixed = QuantumCircuit(2)

    for gate in qc_trans:
        qc_fixed.append(gate)
    for q in [0,1]:
        if num_gates[q] == 0:
            for j in range(4):
                qc_fixed.x(q)
        elif num_gates[q] == 1:
            qc_fixed.x(q)
            qc_fixed.sx(q)
            qc_fixed.sx(q)
        elif num_gates[q] == 2:
            qc_fixed.x(q)
            qc_fixed.x(q)
        else:
            raise ValueError('Circuit contains too many gates.')

    qc_fixed.cz(0,1)
    for i in range(4):
        qc_fixed.x([0,1])
    qc_fixed.cz(0,1)
    for i in range(4):
        qc_fixed.x([0,1])

    return qc_fixed


def two_qubit_pauli_rotation_two_czs_in_generic_form(qc_trans):
    """
    Generates a two-qubit Pauli rotation in generic form for IBM hardware
    for the case where the rotation is not separable. 
    Returns QuantumCircuit.
    """
    if qc_trans.num_qubits != 2:
        raise ValueError('Input is not a 2-qubit circuit')
    
    # Split gate into three circuit sections
    qc_trans_gates_separated = [[],[],[]]
    circuit_section_counter = 0
    for gate in qc_trans:
        if gate.operation.name == 'cz':
            circuit_section_counter += 1
        else:
            qc_trans_gates_separated[circuit_section_counter].append(gate)

    # Rebuild the circuit, fixing each section
    qc_fixed = QuantumCircuit(2)
    for i in range(3):
        section_gates = qc_trans_gates_separated[i]
        num_section_gates = {0:0, 1:0}
        for gate in section_gates:
            if gate.operation.name in ['sx','x']:
                qubit = [qc_trans.find_bit(q).index for q in gate.qubits][0]
                num_section_gates[qubit] += 1
        for gate in section_gates:
            qc_fixed.append(gate)
        for q in [0,1]:
            if num_section_gates[q] == 0:
                for j in range(4):
                    qc_fixed.x(q)
            elif num_section_gates[q] == 1:
                qc_fixed.x(q)
                qc_fixed.sx(q)
                qc_fixed.sx(q)
            elif num_section_gates[q] == 2:
                qc_fixed.x(q)
                qc_fixed.x(q)
            else:
                print(qc_trans.draw())
                raise ValueError('Circuit section contains too many gates.')
        if i in [0,1]:
            qc_fixed.cz(0,1)

    return qc_fixed


def two_qubit_pauli_rotation_in_generic_form(P, theta):
    """
    Generates a two-qubit Pauli rotation in generic form for IBM hardware.
    Returns QuantumCircuit.
    """
    # Transpile circuit normally
    qc_trans = QuantumCircuit(2)
    qc_trans.append(HamiltonianGate(Pauli(P[::-1]), time=theta/2),[0,1])
    qc_trans = transpile(qc_trans, basis_gates=['cz', 'id', 'rz', 'sx', 'x'], coupling_map=[[0,1]], initial_layout=[0,1])

    # Count how many cz gates
    gate_counts = qc_trans.count_ops()
    if 'cz' in gate_counts:
        num_cz_gates = gate_counts['cz']
    else:
        num_cz_gates = 0
    
    # If no cz gates (pi rotations) then just build the whole circuit on top
    if num_cz_gates == 0:
        qc = two_qubit_pauli_rotation_zero_czs_in_generic_form(qc_trans)

    # We exclude case with one cz gate (pi/2 rotations) - approximate with pi/2 + epsilon
    if num_cz_gates == 1:
        return two_qubit_pauli_rotation_in_generic_form(P, theta+1e-8)
        raise ValueError('There was only one cz gate in the transpiled circuit.')

    # If two cz gates then just fix the beginning and end of the circuit
    if num_cz_gates == 2:
        qc = two_qubit_pauli_rotation_two_czs_in_generic_form(qc_trans)

    return qc


def gates_list_to_transpiled_circuit(gates_list, num_qubits):
    """
    Takes in list of Pauli rotation gates and returns a transpiled circuit
    for IBM hardware with consistent compilation across each Pauli rotation. 
    List elements can be [P, list of qubits, angle] or ['barrier'] for barriers.
    Returns QuantumCircuit
    """
    qc = QuantumCircuit(num_qubits)

    for i in range(len(gates_list)):
        
        if gates_list[i][0] == 'barrier':
            qc.barrier()
        elif gates_list[i][0] == 'I':
            qc.rz(1e-9, gates_list[i][1])
        else:
            P, Qs, theta = gates_list[i]
           
            if len(P) == 1:
                qc_P = single_qubit_pauli_rotation_in_generic_form(P, theta)
                qc = qc.compose(qc_P, qubits=Qs)
          
            else:
                qc_P = two_qubit_pauli_rotation_in_generic_form(P, theta)
                qc = qc.compose(qc_P, qubits=Qs)
    
    return qc


def transpiled_rx(theta):
    """
    Consistent IBM transpilation of Rx(theta) gate. 
    Returns QuantumCircuit
    """
    qc = QuantumCircuit(1)
    qc.rz(pi/2, 0)
    qc.sx(0)
    qc.rz(pi+theta, 0)
    qc.sx(0)
    qc.rz(5*pi/2, 0)
    return qc


def get_layout(qc):
    """
    Gets hardware layout of a transpiled QuantumCircuit object
    """
    registers = get_transpiled_registers(qc)
    for register_tmp in registers:
        if(register_tmp.name != 'ancilla'):
            register = register_tmp

    initial_layout = qc.layout.initial_layout

    layout = []
    for i in range(len(register)):
        for j in range(len(initial_layout)):
            if initial_layout[j] in register and register.index(initial_layout[j]) == i:
                layout.append(j)

    return layout


def apply_layout(transpiled_circ, nontranspiled_circ, backend):
    """
    Applies the transpilation layout of transpiled_circ to non_transpiled_circ, so that both are
    transpiled to backend using the same active qubits
    """

    layout = get_layout(transpiled_circ)
    if len(layout) != nontranspiled_circ.num_qubits:
        raise ValueError('Nontranspiled circuit contains a different number of active qubits to the transpiled circuit.')

    new = QuantumCircuit(QuantumRegister(backend.num_qubits), transpiled_circ.cregs[0])
    for gate in nontranspiled_circ:
        if gate.operation.name == 'barrier':
            new.barrier()
        else:
            qubits =[nontranspiled_circ.find_bit(q).index for q in gate.qubits]
            new.append(gate.operation, [layout[q] for q in qubits], gate.clbits)

    new = transpile(new, backend=backend, optimization_level=0)
    new.layout.initial_layout = transpiled_circ.layout.initial_layout
    new.layout.input_qubit_mapping = transpiled_circ.layout.input_qubit_mapping
    new.layout._input_qubit_count = transpiled_circ.layout._input_qubit_count
    new.layout._output_qubit_list = transpiled_circ.layout._output_qubit_list
    new.layout.final_layout = transpiled_circ.layout.final_layout

    return new


def save_circuit_with_metadata(qc, filename):
    """
    Save QuantumCircuit to txt file, preserving metadata
    """
    qasm_str = dumps(qc)

    metadata = qc.metadata
    for arg in metadata:
        if type(metadata[arg]) == np.ndarray:
            metadata[arg] = metadata[arg].tolist()

    metadata_str = 'METADATA=' + str(metadata)
    with open(filename, "w") as f:
        f.write(qasm_str)
        f.write(metadata_str)


def load_circuit_with_metadata(filename):
    """
    Load QuantumCircuit from txt file, preserving metadata
    """
    with open(filename) as f:
        data = f.read().split('\n')
    for i, line in enumerate(data[::-1]):
        if len(line) >= 9 and line[:9] == 'METADATA=':
            k = len(data)-i-1
            metadata_str = line[9:] + ''.join([data[j] for j in range(len(data)) if j>k])
            metadata = literal_eval(metadata_str)
            qasm_str = ''.join([x for x in data[:k]])
            break
        else:
            qasm_str = ''.join([x for x in data])
    qc_loaded = loads(qasm_str)
    qc_loaded.metadata = metadata
    return qc_loaded