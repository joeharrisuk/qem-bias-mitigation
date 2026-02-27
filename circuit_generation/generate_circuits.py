"""
Functions for parsing the application and benchmark circuits over to error_mitigation 
"""

import numpy as np
pi = np.pi

from .helper_functions import  gates_list_to_transpiled_circuit
from error_mitigation.custom_transpile import em_bm_transpile, em_bm_transpile_entangled, em_bm_transpile_paulis
from .application_circuits import application_circuit
from .benchmark_circuits import bm_from_app_IBM_transpiled, bm_circuit_from_app_pauli_rots_list
import numpy as np
from qiskit.providers.fake_provider import *
from qiskit.converters import circuit_to_dag, dag_to_circuit
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit import QuantumCircuit
import qiskit.qasm3
from qiskit_ibm_runtime.fake_provider import FakeTorino
from circuit_generation.circuit_checks import check_circuit_list

from copy import deepcopy


def transpile_against_backend(qc, backend, initial_layout=None, ol = 3):
    if len(qc.qubits) != backend.num_qubits:
        circ = QuantumCircuit(qc.qubits)
        for gate in qc.data:
            circ.append(gate)
    else:
        circ = qc
    pass_manager = generate_preset_pass_manager(
        optimization_level = ol,
        backend = backend,
        initial_layout = initial_layout
    )
    return pass_manager.run(circ)


def populate_layer(data, circ):
    container = []
    for instruction in data:
        qubits = instruction.qubits
        name = instruction.operation.name
        params = instruction.operation.params
        
        qubit_indices = [circ.find_bit(q).index for q in qubits]
        
        gate = (name, )
        if(len(qubit_indices)==1):
            gate += (qubit_indices[0],)
        else:
            gate += (tuple(qubit_indices),)
        
        if(params != None and len(params)!=0):
            gate += (tuple(params),)
            
        container += [gate]
    return container


def qiskit_to_pastaQ(trans_circ, sort_by_layer = False):
    if sort_by_layer:
        layer_circuits = [dag_to_circuit(x['graph']) for x in circuit_to_dag(trans_circ).layers()]
        gates_out = []
        for layer in layer_circuits:
            data = layer.data
            layer_out = populate_layer(data, layer)
            gates_out += [layer_out]
    else:
        gates_out = populate_layer(trans_circ.data, trans_circ)
        
    return gates_out


def count_gates(qc: QuantumCircuit):
    gate_count = { qubit: 0 for qubit in qc.qubits }
    for gate in qc.data:
        for qubit in gate.qubits:
            gate_count[qubit] += 1
    return gate_count


def remove_idle_wires(qc: QuantumCircuit):
    qc_out = deepcopy(qc)
    gate_count = count_gates(qc_out)
    for qubit, count in gate_count.items():
        if count == 0:
            qc_out.qubits.remove(qubit)
    return qc_out


def get_qubit_indices(qc: QuantumCircuit, qubits = None):
    if qubits == None:    
        qubits = qc.qubits
    
    qubit_indices = [qc.find_bit(q).index for q in qubits]
    return qubit_indices

    

def prepare_circuits_ibm(settings):
    assert settings.bm_type == 'ibm'

    # Extract settings
    app_name, app_params, bm_type = settings.app_name, settings.app_params, settings.bm_type
    num_qubits = settings.num_qubits

    # Generate application circuit
    if app_name == 'ki':
        num_layers, tx, tzz = app_params
        #args = num_qubits, num_layers, tx, tzz
        app_qc = application_circuit(bm_type, app_name, num_qubits, num_layers, tx, tzz)

    # Do the transpilation with appropriate bm generator
    circuits_to_submit = em_bm_transpile(app_qc, settings, bm_generator=bm_from_app_IBM_transpiled)

    return circuits_to_submit


def prepare_circuits_entangled(settings):
    assert settings.bm_type == 'entangling'

    # Extract settings 
    app_name, app_params, bm_type = settings.app_name, settings.app_params, settings.bm_type
    num_qubits = settings.num_qubits
    num_layers, tx, tzz = app_params

    # Generate base application and benchmarking circuits
    forward, backward = application_circuit(bm_type, app_name, num_qubits, num_layers, tx, tzz)
    app_qc = forward.copy()
    app_qc.barrier()
    app_qc.append(forward, [i for i in range(num_qubits)])

    bm_qc = forward.copy()
    bm_qc.barrier()
    bm_qc.append(backward, [i for i in range(num_qubits)])

    # Transpile circuits with same Pauli twirling randomization
    seed = np.random.randint(10000)
    app_circuits_to_submit = em_bm_transpile_entangled(app_qc, settings, rng_seed=seed)
    bm_circuits_to_submit = em_bm_transpile_entangled(bm_qc, settings, rng_seed=seed, bm=True, 
                                                        transpiled_circ=app_circuits_to_submit[0])
    
    if settings.trex:
        trex_calib_circuits = app_circuits_to_submit[:settings.ncirc]
        circuits_to_submit = trex_calib_circuits
        for i in range(settings.ncirc, len(app_circuits_to_submit)):
            circuits_to_submit.append(app_circuits_to_submit[i])
            circuits_to_submit.append(bm_circuits_to_submit[i])
    else:
        circuits_to_submit = []
        for i in range(len(app_circuits_to_submit)):
            circuits_to_submit.append(app_circuits_to_submit[i])
            circuits_to_submit.append(bm_circuits_to_submit[i])

    return circuits_to_submit
    

def prepare_circuits_pauli(settings):
    assert settings.bm_type == 'pauli'

    settings.base_ol = 0
    # Extract settings 
    app_name, app_params, bm_type = settings.app_name, settings.app_params, settings.bm_type
    num_qubits = settings.num_qubits
    num_layers, t1, t2 = app_params

    # Generate application circuit
    app_qc_pauli_rots_list = application_circuit(bm_type, app_name, num_qubits, num_layers, t1, t2, [q for q in range(num_qubits)])
    app_qc = gates_list_to_transpiled_circuit(app_qc_pauli_rots_list, num_qubits)

    # Generate random benchmarking circuits
    bm_qcs = []
    for _ in range(settings.num_bm_circs):
        bm_qc_pauli_rots_list = bm_circuit_from_app_pauli_rots_list(num_qubits, app_qc_pauli_rots_list)
        bm_qc = gates_list_to_transpiled_circuit(bm_qc_pauli_rots_list, num_qubits)
        bm_qcs.append(bm_qc)

    # Transpile all circuits
    seed = np.random.randint(10000)
    app_circuits_to_submit = em_bm_transpile_paulis(app_qc, settings, rng_seed=seed)
    bm_circuits_to_submit = []
    for i in range(settings.num_bm_circs):
        if settings.trex:
            bm_circuits_to_submit.append(em_bm_transpile_paulis(bm_qc, settings, rng_seed=seed, bm=True, 
                                                        transpiled_circ=app_circuits_to_submit[0])[settings.ncirc:]) # Ignore the TREX calibration circuits
        else:
            bm_circuits_to_submit.append(em_bm_transpile_paulis(bm_qc, settings, rng_seed=seed, bm=True, 
                                                        transpiled_circ=app_circuits_to_submit[0]))

    # Organise them into (app, bm, bm ...) at each ZNE level
    if settings.trex:
        trex_calibration_circuits = app_circuits_to_submit[:settings.ncirc]
        circuits_to_submit = trex_calibration_circuits
        for i in range(settings.ncirc, len(app_circuits_to_submit)):
            circuits_to_submit.append(app_circuits_to_submit[i])
            for bm_list in bm_circuits_to_submit:
                circuits_to_submit.append(bm_list[i-settings.ncirc])
    else:
        circuits_to_submit = []
        for i in range(len(app_circuits_to_submit)):
            circuits_to_submit.append(app_circuits_to_submit[i])
            for bm_list in bm_circuits_to_submit:
                circuits_to_submit.append(bm_list[i])

    return circuits_to_submit


def prepare_circuits(settings):
    bm_type = settings.bm_type
    if bm_type == 'pauli':
        circuits_to_submit = prepare_circuits_pauli(settings)
    elif bm_type == 'ibm':
        circuits_to_submit = prepare_circuits_ibm(settings)
    elif bm_type == 'entangling':
        circuits_to_submit = prepare_circuits_entangled(settings)
    else:
        raise ValueError('bm_type', bm_type, ' not supported.')
    
    # Run sanity checks on circuits
    check_circuit_list(circuits_to_submit, settings)
    return circuits_to_submit


def count_name_gates(qc: QuantumCircuit):
        gate_count = { qubit: dict() for i,qubit in enumerate(qc.qubits) }
        for gate in qc.data:
            for qubit in gate.qubits:
                if (not gate.name in gate_count[qubit]):    
                    gate_count[qubit][gate.name] = 1
                else:
                    gate_count[qubit][gate.name] += 1
        return gate_count


def load_circuit(full_path, backend = "torino"):
    if backend == "torino":
        backend = FakeTorino()
    circ = qiskit.qasm3.load(full_path)
    circ = transpile_against_backend(circ, backend, ol = 0)

    gate_counts = count_name_gates(circ)
    nq = 0
    qubits = []
    edges = []
    for qi, qubit in enumerate(circ.qubits):
        if gate_counts[qubit]["delay"] == gate_counts[qubit]["measure"] == gate_counts[qubit]["barrier"] == 1: 
            continue
        else:
            qubits += [qi]
            nq += 1
            if gate_counts[qubit]["cz"] == 20:
                edges += [qi]

    edge_neighbors = [i for i in backend.coupling_map.neighbors(edges[0]) if i in qubits ]

    path = [edges[0]]
    reg = circ.qregs[0]
    num_iterations = -1
    while len(path) != 100 and num_iterations !=100:
        num_iterations += 1
        for gate in circ.data: 
            name = gate.name 
            qubits = [reg.index(qi) for qi in gate.qubits]
            if gate.name =="cz" and path[-1] in qubits:
                print(qubits)
                pair = np.array(qubits)[[qi != path[-1] for qi in qubits]]
                if not pair in path:
                    path += [pair.item()]
                    print(path)

    layout = path
    circ = qiskit_to_pastaQ(circ, sort_by_layer=True)

    return layout, circ


