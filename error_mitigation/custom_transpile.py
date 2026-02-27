import copy
import numpy as np
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit import Delay, CircuitInstruction
from qiskit.dagcircuit import DAGCircuit
from qiskit.transpiler import PassManager, InstructionDurations
from qiskit.transpiler.basepasses import TransformationPass
from qiskit.circuit.library import (IGate, XGate, YGate, ZGate, CXGate, ECRGate, CZGate)
from qiskit.quantum_info import Operator
from itertools import combinations
from qiskit.transpiler.passes import ALAPScheduleAnalysis, PadDynamicalDecoupling, \
                                     GatesInBasis, Optimize1qGatesSimpleCommutation, Optimize1qGatesDecomposition
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from circuit_generation.helper_functions import apply_layout
from qiskit.transpiler.layout import Layout


def generate_pauli_twirling_sets( two_qubit_gate ):
    """Generate the Pauli twirling sets for a given 2Q gate
    
    Sets are ordered such that gate[0] and gate[1] are pre-roations
    applied to control and target, respectively.  gate[2] and gate[3]
    are post-rotations for control and target, respectively.
    
    Parameters:
        two_qubit_gate (Gate): Input two-qubit gate
        
    Returns:
        list: List of all twirling gate sets
    """
    # Single qubit Pauli gates
    I = IGate()
    Z = ZGate()
    X = XGate()
    Y = YGate()
    
    # Generate 16 element list of Pauli gates, each repeated 4 times
    operator_list = [I, Z, X, Y]*4
    # This is the target unitary to which our twirled circuit should match
    target_unitary = Operator(two_qubit_gate.to_matrix())
    twirling_sets = []
    
    # For every combination in 16 choose 4 make a circuit and look for equivilence
    for gates in combinations(operator_list, 4):
        # Build a circuit for our twirled 2Q gate
        qc = QuantumCircuit(2)
        qc.append(gates[0], [0])
        qc.append(gates[1], [1])
        qc.append(two_qubit_gate, [0, 1])
        qc.append(gates[2], [0])
        qc.append(gates[3], [1])
        
        norm = np.linalg.norm(Operator.from_circuit(qc)-target_unitary)
        
        phase = None
        # If unitaries match we have a phase of zero
        if abs(norm) < 1e-15:
            phase = 0
        # If unitaries differ by a phase of pi, shift by pi
        elif abs(norm-4) < 1e-15:
            phase = np.pi

        if phase is not None:
            qc.global_phase += phase
            # Verify that our twirled circuit is a valid replacement
            assert Operator.from_circuit(qc) == target_unitary
            twirl_set = (gates, phase)
            # Check that set does not already exist
            if twirl_set not in twirling_sets:
                twirling_sets.append(twirl_set)
            
    return twirling_sets

class PauliTwirling( TransformationPass ):
    """Pauli twirl an input circuit.
    """
    def __init__(self, twirling_gate, seed=None, zne_level=1):
        """
        Parameters:
            twirling_gate (str): Which gate to twirl
            seed (int): Seed for RNG, should be < 2e32
        """
        super().__init__()
        self.twirling_groups = {} 
        
        self.twirl_set = generate_pauli_twirling_sets(CXGate())
        self.twirling_groups[CXGate().name] = self.twirl_set
        self.twirl_set = generate_pauli_twirling_sets(ECRGate())
        self.twirling_groups[ECRGate().name] = self.twirl_set
        self.twirl_set = generate_pauli_twirling_sets(CZGate())
        self.twirling_groups[CZGate().name] = self.twirl_set
        
        # This is the target gate to twirl
        self.twirling_gate = twirling_gate
        # Get the twirling set from the dict we generated above
        # This should be repalced by a cached version in practice
        self.twirling_set = self.twirling_groups[self.twirling_gate]
        # Length of the twirling set to bound RNG generation
        self.twirling_len = len(self.twirling_set)
        # Seed the NumPy RNG
        self.rng = np.random.default_rng(seed)
        
        if zne_level in [1,3,5,7,9,12]:
            self.zne_level = zne_level
        else:
            print("!!!!!!!!!!!!!\n\t\tReseting zne_level to , because "+zne_level+" was given\n!!!!!!!!!!!!!!!")
            self.zne_leve = zne_level

    def run(self, dag):
        """Insert Pauli twirls into input DAG
        
        Parameters:
            dag (DAGCircuit): Input DAG
        
        Returns:
            dag: DAG with twirls added in-place
        """
        for run in dag.collect_runs([self.twirling_gate]):
            for node in run:
                
                # Make a small DAG for the twirled circuit we are going to insert
                twirl_dag = DAGCircuit()
                # Add a register of qubits (here always 2Q)
                qreg = QuantumRegister(2)
                twirl_dag.add_qreg(qreg)
                
                # inject the zne_level, repeating the two qubit operation redundantly
                for repeat in range(self.zne_level):
                    # Generate a random int to specify the twirling gates
                    twirl_idx = self.rng.integers(0, self.twirling_len)
                    # Get the randomly selected twirling set
                    twirl_gates = self.twirling_set[twirl_idx][0]
                    twirl_phase = self.twirling_set[twirl_idx][1]
                    # gate[0] pre-applied to control
                    twirl_dag.apply_operation_back(twirl_gates[0], [qreg[0]])
                    # gate[1] pre-applied to target
                    twirl_dag.apply_operation_back(twirl_gates[1], [qreg[1]])
                    # Insert original gate
                    twirl_dag.apply_operation_back(node.op, [qreg[0], qreg[1]])
                    # gate[2] pre-applied to control
                    twirl_dag.apply_operation_back(twirl_gates[2], [qreg[0]])
                    # gate[3] pre-applied to target
                    twirl_dag.apply_operation_back(twirl_gates[3], [qreg[1]])
                    # Add a global phase gate to account for possible phase difference
                    twirl_dag.global_phase += twirl_phase
                # Replace the target gate with the twirled version
                dag.substitute_node_with_dag(node, twirl_dag)
        return dag

def generate_x( N, seed = None ):
    flip = ['I','X']
    string = [flip[i] for i in np.random.randint(0,high=2,size=N) ]
    return string

from qiskit.circuit import Qubit
def trex_pass( circ_base, trex_gates,  register, seed = None  ):
    """
    Applies TREX twirling to transpiled circuit
    """
    # Add missing qubits
    qreg = circ_base.qregs[0]
    circ_base_qubits = circ_base.qubits
    for i in range(qreg.size):
        qubit = Qubit(register=qreg, index=i)
        if qubit not in circ_base_qubits:
            circ_base.qubits.append(qubit)

    circ = circ_base.copy( )
    num_qubits = register.size
    Pq = generate_x(num_qubits, seed = seed)

    for qubit_index, gate in enumerate(reversed(Pq)):
        circ.append(trex_gates[gate],[register[qubit_index]])            

    return circ, Pq

def trex( settings, circ_base, register, seed = None ):
    """
    Generates list of TREX-twirled circuits from base transpiled circuit
    """
    N_circs = settings.ncirc
    trex_gates = dict()
    trex_gates['I'] = IGate()
    trex_gates['X'] = XGate()

    circs = []
    Pqs   = []
    for i in range(N_circs):
        circ, Pq = trex_pass( 
            circ_base, 
            trex_gates, 
            register,
            seed = seed
        )
        Pqs.append( Pq )
        circs.append( circ )
    return circs, Pqs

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
    Gets list of transpiled quantum registers from a QuantumCircuit object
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


def em_transpile(settings,zne_level=1,initial_layout=[None], rng_seed = None, optimize_1q = True):
    """
    Returns a list, out, of transpiled modified circuits in the following order:
        if settings.trex : 
            out[0:settings.ncirc] = trex calibration
            out[settings.ncirc:2*settings.ncirc] = twirled and trexed at ZNE level 1
            if settings.zne :
                every block of length settings.ncirc onward will be at the ZNE levels 3, 5, etc
        else:
            if settings.zne :
                every block of length will be a given ZNE level
    If bm_circ is given, then the benchmarking circuit will be inserted after every transpiled base_circ
    
    Parameters
    ----------
    base_circ : QuantumCircuit 
        logical circuit to mitigate
    settings : EMSetting class
        mitigation options
    base_circ = None : QuantumCircuit 
        logical circuit for benchmarking the base_circ

    Returns
    -------
    out: list of mitigated transpiled circuits in blocks of settings.ncirc

    """
    pass_manager = generate_preset_pass_manager(
        settings.base_ol,
        backend = settings.backend
    )
    if (type(initial_layout) is not list) and (type(initial_layout) is not Layout):
        pass
    elif(  initial_layout[0] != None):

        pass_manager.layout = generate_preset_pass_manager(
            settings.base_ol,
            backend = settings.backend,
            initial_layout = initial_layout
        ).layout
        pass_manager.routing = generate_preset_pass_manager(
            settings.base_ol,
            backend = settings.backend,
            initial_layout = initial_layout
        ).routing
    
    if( settings.twirl ):
        from qiskit.transpiler.passes import GatesInBasis, Optimize1qGatesSimpleCommutation, Optimize1qGatesDecomposition

        pass_manager.post_optimization = PassManager( 
            [ PauliTwirling(settings.gate_twirl, zne_level=zne_level, seed = rng_seed) ] 
        )
        pass_manager.post_optimization += generate_preset_pass_manager(
            settings.base_ol,
            backend = settings.backend
        ).translation
        steps = []
        if optimize_1q:
            steps += [
                Optimize1qGatesDecomposition( settings.backend.target.operation_names  ),
                Optimize1qGatesSimpleCommutation( 
                    basis = [ x for x in settings.backend.target.operation_names ], 
                run_to_completion = True
                )
            ]
        steps += [
            GatesInBasis(                     
                basis_gates = [ x for x in settings.backend.operation_names ] 
            )
        ]
        pass_manager.post_optimization += PassManager(
            steps
        )
    if( settings.dd ):
        from qiskit.transpiler.passes import ALAPScheduleAnalysis, PadDynamicalDecoupling
        backend_durations = InstructionDurations.from_backend(settings.backend)
        dd_seq = [ XGate(), XGate() ]
        scheduling_pm = PassManager(
            [
                ALAPScheduleAnalysis(   
                    backend_durations         
                ),
                PadDynamicalDecoupling(
                    backend_durations,
                    dd_seq,
                    target=settings.backend.target
                ),
            ]
        )
        pass_manager.scheduling += scheduling_pm
    return pass_manager

def check_trex_transpiled_layouts( trans_circ, trans_calibration_circs, **kwargs ):
    """
    Checks consistency between transpiled circuit and TREX calibration circuits
    """
    calibration_layouts = [ get_transpiled_layout( circ ) for circ in trans_calibration_circs ]
    
    for circ in calibration_layouts:
        if( get_transpiled_layout( trans_circ ) != circ ):
            print("Trex Circuit, index "+str(circ)+" has incompatible calibration layout!")

def setup_blank_trex( settings, trans_circ ): 
    """
    Generate TREX calibration circuits
    """
    layouts =  get_transpiled_layout( trans_circ ) 
    
    registers = get_transpiled_registers( trans_circ )
    
    ancilla = None
    for register_tmp in registers:
        if(register_tmp.name == 'ancilla'):
            ancilla = register_tmp
        else:
            register = register_tmp
    
    if ancilla != None:
        calibration_circ  = QuantumCircuit( register, ancilla )
    else:
        calibration_circ = QuantumCircuit(register)
        
    circs, Pqs = trex(
        settings,
        calibration_circ, 
        register
    )
    
    for circ in circs:
        circ.measure_active()
    
    tmpSet = copy.copy(settings)
    tmpSet.dd = False
    tmpSet.twirl = False
    tmpSet.zne = False
    transpiler = em_transpile( 
        tmpSet,
        initial_layout = layouts
    )
    trans_calibration_circs = transpiler.run(circs)
    
    for circ_i, circ in enumerate( trans_calibration_circs ):
        circ.metadata["trex_calibration"] = Pqs[circ_i]
    
    
    final_calibration_layouts = [ get_transpiled_layout( circ ) for circ in trans_calibration_circs ]
    
    """ Check that the TREX calibration circuits have the same final_layout """
    check_trex_transpiled_layouts( 
        trans_circ, 
        trans_calibration_circs
    )
    
    return trans_calibration_circs

def combine_delays(qc):
    """
    Combines neighbouring delay gates in a QuantumCircuit
    """
    num_qubits = qc.num_qubits
    gates_by_qubit = {q:[] for q in range(num_qubits)}
     
    # Separate gates by qubit
    for gate in qc:
        if gate.operation.name not in ['cz','x','sx','rz','id','delay','measure']:
            print(gate)
            raise ValueError('Gate not in basis gate set')
        qubit_nums = [qc.find_bit(q).index for q in gate.qubits]
        for q in qubit_nums:
            gates_by_qubit[q].append(gate)

    # For each qubit, combine neighbouring delay gates into one
    new_gates_by_qubit = {}
    for q in range(num_qubits):
        gates_list = gates_by_qubit[q]
        L = len(gates_list)
        new_gates_list = []
        i = 0
        while i < L:
            current_gate = gates_list[i]
            if current_gate.operation.name == 'delay' and i < L-1:
                number_of_future_delays = 0
                for j in range(L-i-1):
                    if gates_list[i+j+1].operation.name == 'delay':
                        number_of_future_delays += 1
                    else:
                        break
                if number_of_future_delays == 0:
                    new_gates_list.append(current_gate)
                    i += 1
                else:
                    total_duration = current_gate.operation.duration
                    for j in range(number_of_future_delays):
                        total_duration += gates_list[i+j+1].operation.duration
                    delay = Delay(duration=total_duration)
                    new_gate = CircuitInstruction(operation=delay, qubits=current_gate.qubits)
                    new_gates_list.append(new_gate)
                    i += number_of_future_delays + 1

            else:
                new_gates_list.append(current_gate)
                i += 1

        new_gates_by_qubit[q] = new_gates_list

    # Reconstruct circuit
    qc_new = qc.copy()
    qc_new.data = []

    done = False
    while not done:

        # Append all possible single-qubit gates to circuit
        for q in range(num_qubits):
            single_qubit_gates = True
            while single_qubit_gates:
                if len(new_gates_by_qubit[q]) > 0 and len(new_gates_by_qubit[q][0].qubits) == 1:
                    qc_new.append(new_gates_by_qubit[q][0])
                    del new_gates_by_qubit[q][0]
                else:
                    single_qubit_gates = False

        # Append all possible two-qubit gates to circuit
        for q in range(num_qubits):
            if len(new_gates_by_qubit[q]) > 0 and len(new_gates_by_qubit[q][0].qubits) == 2:
                qubit_indices = [qc.find_bit(q).index for q in new_gates_by_qubit[q][0].qubits]
                if new_gates_by_qubit[qubit_indices[0]][0] == new_gates_by_qubit[qubit_indices[1]][0]:
                    qc_new.append(new_gates_by_qubit[q][0])
                    del new_gates_by_qubit[qubit_indices[0]][0]
                    del new_gates_by_qubit[qubit_indices[1]][0]
        
        if sum([len(new_gates_by_qubit[q]) for q in range(num_qubits)]) == 0:
            done = True

    return qc_new

def em_bm_transpile( base_circ, settings, bm_generator = None, rng_seed = None ):
    """
    Applies QEM transpilation for benchmark and application circuits given generation method,
    ensuring gate consistency and the same Pauli twirling instances if rng_seed given
    """
    
    tmp = base_circ.copy()
    if len(base_circ.get_instructions("measure")) == 0:
        tmp.measure_active()
    else:
        base_circ.remove_final_measurements()

    base_transpiler = generate_preset_pass_manager(
        settings.base_ol,
        backend = settings.backend
    )
    qc_t = base_transpiler.run(tmp)

    initial_layout = qc_t.layout.initial_layout
    base_transpiler = generate_preset_pass_manager(
        settings.base_ol,
        backend = settings.backend,
        initial_layout = initial_layout
    )
    base_transpiler.layout = generate_preset_pass_manager(
        settings.base_ol,
        backend = settings.backend,
        initial_layout = initial_layout
    ).layout
    base_transpiler.routing = generate_preset_pass_manager(
        settings.base_ol,
        backend = settings.backend,
        initial_layout = initial_layout
    ).routing

    registers = get_transpiled_registers( qc_t )

    null_transpiler = generate_preset_pass_manager(0,backend = settings.backend)

    for register_tmp in registers:
        if(register_tmp.name == 'ancilla'):
            ancilla = register_tmp
        else:
            register = register_tmp
    

    measurements = qc_t.get_instructions("measure")
    qubits = np.array([qc_t.qregs[0].index(m.qubits[0]) for m in measurements])
    clbit_indices = np.array([qc_t.cregs[0].index(m.clbits[0]) for m in measurements])
    clbits = [qc_t.clbits[i] for i in clbit_indices]
    argsort = np.argsort(clbit_indices)
    clbit_indices = np.sort(clbit_indices)
    qubit_indices = qubits[argsort]
    qubits = [qc_t.qregs[0][qi] for i,qi in enumerate(qubit_indices)]

    trans_circs = []

    for l in settings.zne_levels:
        optimizer = em_transpile(settings,zne_level=l,rng_seed = rng_seed, optimize_1q=True)
        if( settings.trex ):
            if l == 1:
                trans_calibration_circs = setup_blank_trex( settings, qc_t )
                for i, circ in enumerate(trans_calibration_circs):
                    trans_circs += [ circ ]
            
            # generate settings.ncirc number of trex-ed circuits, i.e. with IX strings on end
            circs, Pqs = trex( 
                settings,
                base_circ, 
                register
            )
        
        else:
            circs = [base_circ.copy() for i in range(settings.ncirc)]
        
        for circ_i, circ in enumerate( circs ):
                circ.measure_active()
                qc = QuantumCircuit(register,ancilla,qc_t.cregs[0])
                for gate in circ:
                    if gate.name == "measure":
                        gate_qubit_indices = [register.index(i) for i in gate.qubits]
                        gate_clbit_indices = [qc_t.cregs[0].index(i) for i in gate.clbits]
                        qc.append(
                            gate.operation, 
                            [register[qi] for qi in gate_qubit_indices],
                            [qc_t.cregs[0][ci] for ci in gate_clbit_indices]
                        )
                    else:        
                        gate_qubit_indices = [register.index(i) for i in gate.qubits]
                        qc.append(
                            gate.operation,
                            [register[qi] for qi in gate_qubit_indices]
                        )
                
                qc = base_transpiler.run(qc)
                qc = optimizer.post_optimization.run(qc)
                qc = optimizer.scheduling.run(qc)
                qc = null_transpiler.run(qc)
                
                qc.metadata["trex"] = Pqs[circ_i]
                qc.metadata["zne_level"] = l
                qc.metadata["circuit_type"] = "app_" + str(circ_i)
                trans_circs += [qc]
                
                if bm_generator != None:
                    bm = bm_generator(qc)
                    bm.metadata["circuit_type"] = "bm_" + str(circ_i)
                    trans_circs += [bm]

    if settings.izne:
        for circ in trans_circs[settings.ncirc::2]:
            tmp = circ.copy() 
            tmp.remove_final_measurements() 
            if settings.trex: # remove trex flip
                Pq = np.flip(tmp.metadata["trex"])
                for qi,q in enumerate(qubit_indices):
                    if Pq[qi] == "X":
                        tmp.x(q)
            
            tmpinv = tmp.inverse()
            tmpinv = null_transpiler.run(tmpinv)
            tmpinv = PassManager(
                [
                    Optimize1qGatesDecomposition(     settings.backend.target.operation_names                   ),
                    
                    Optimize1qGatesSimpleCommutation( basis = \
                                                        [ x for x in settings.backend.target.operation_names ], 
                                                    run_to_completion = True                         ),
                    
                    GatesInBasis(                     basis_gates = \
                                                        [ x for x in settings.backend.operation_names ]        )
                ]
            ).run(tmpinv)
            tmp = tmp.compose(tmpinv)
            if settings.trex: # generate new trex
                num_qubits = len(qubit_indices)
                Pq = generate_x(num_qubits)
                for qi,q in enumerate(qubit_indices):
                    if Pq[qi] == "X":
                        tmp.x(q)
                tmp.metadata["trex"] = np.flip(Pq)

            # add back in measurements
            tmp.add_register(qc_t.cregs[0])
            for gate in circ:
                if gate.name == "measure":
                    gate_qubit_indices = [qc_t.qregs[0].index(i) for i in gate.qubits]
                    gate_clbit_indices = [qc_t.cregs[0].index(i) for i in gate.clbits]
                    tmp.append(
                        gate.operation, 
                        [qc_t.qregs[0][qi] for qi in gate_qubit_indices],
                        [qc_t.cregs[0][ci] for ci in gate_clbit_indices]
                    )
            
            # Combine delay gates
            tmp = combine_delays(tmp)
            
            tmp.metadata["trex"] = np.flip(Pq)
            tmp.metadata["inverse"] = True
            trans_circs += [tmp]

            if bm_generator != None:
                bm = bm_generator(tmp)
                bm.metadata["circuit_type"] = "bm_" + str(circ_i)
                trans_circs += [bm]

    return trans_circs

def em_bm_transpile_entangled(base_circ, settings, rng_seed = None, bm=False, transpiled_circ = None):
    """
    Applies QEM transpilation for entangled benchmark setting, ensuring gate consistency and the same
    Pauli twirling instances
    """
    qc_t = base_circ.copy()
    if len(base_circ.get_instructions("measure")) == 0:
        qc_t.measure_active()
    else:
        base_circ.remove_final_measurements()

    if not bm:
        
        base_transpiler = generate_preset_pass_manager(
            settings.base_ol,
            backend = settings.backend
        )
        qc_t = base_transpiler.run(qc_t)
        
    else:
        qc_t = apply_layout(transpiled_circ, base_circ, settings.backend)

    initial_layout = qc_t.layout.initial_layout

    base_transpiler = generate_preset_pass_manager(
        settings.base_ol,
        backend = settings.backend,
        initial_layout = initial_layout
    )
    base_transpiler.layout = generate_preset_pass_manager(
        settings.base_ol,
        backend = settings.backend,
        initial_layout = initial_layout
    ).layout
    base_transpiler.routing = generate_preset_pass_manager(
        settings.base_ol,
        backend = settings.backend,
        initial_layout = initial_layout
    ).routing

    registers = get_transpiled_registers( qc_t )

    null_transpiler = generate_preset_pass_manager(0,backend = settings.backend)

    for register_tmp in registers:
        if(register_tmp.name == 'ancilla'):
            ancilla = register_tmp
        else:
            register = register_tmp

    measurements = qc_t.get_instructions("measure")
    qubits = np.array([qc_t.qregs[0].index(m.qubits[0]) for m in measurements])
    clbit_indices = np.array([qc_t.cregs[0].index(m.clbits[0]) for m in measurements])
    clbits = [qc_t.clbits[i] for i in clbit_indices]
    argsort = np.argsort(clbit_indices)
    clbit_indices = np.sort(clbit_indices)
    qubit_indices = qubits[argsort]
    qubits = [qc_t.qregs[0][qi] for i,qi in enumerate(qubit_indices)]

    trans_circs = []

    for l in settings.zne_levels:
        optimizer = em_transpile(settings,zne_level=l,rng_seed = rng_seed, optimize_1q=True)
        if( settings.trex ):
            if l == 1:
                trans_calibration_circs = setup_blank_trex( settings, qc_t )
                for i, circ in enumerate(trans_calibration_circs):
                    trans_circs += [ circ ]
            
            # generate settings.ncirc number of trex-ed circuits, i.e. with IX strings on end
            circs, Pqs = trex( 
                settings,
                base_circ, 
                register
            )
        
        else:
            circs = [base_circ.copy() for i in range(settings.ncirc)]
        
        for circ_i, circ in enumerate( circs ):
                circ.measure_active()
                qc = QuantumCircuit(register,ancilla,qc_t.cregs[0])
                for gate in circ:
                    if gate.name == "measure":
                        gate_qubit_indices = [register.index(i) for i in gate.qubits]
                        gate_clbit_indices = [qc_t.cregs[0].index(i) for i in gate.clbits]
                        qc.append(
                            gate.operation, 
                            [register[qi] for qi in gate_qubit_indices],
                            [qc_t.cregs[0][ci] for ci in gate_clbit_indices]
                        )
                    else:        
                        gate_qubit_indices = [register.index(i) for i in gate.qubits]
                        qc.append(
                            gate.operation,
                            [register[qi] for qi in gate_qubit_indices]
                        )
                
                qc = base_transpiler.run(qc)
                qc = optimizer.post_optimization.run(qc)
                qc = optimizer.scheduling.run(qc)
                qc = null_transpiler.run(qc)
                
                qc.metadata["trex"] = Pqs[circ_i]
                qc.metadata["zne_level"] = l
                if not bm:
                    qc.metadata["circuit_type"] = "app_" + str(circ_i)
                else:
                    qc.metadata["circuit_type"] = "bm_" + str(circ_i)
                trans_circs += [qc]

    if settings.izne:
        for circ in trans_circs[settings.ncirc:]:
            tmp = circ.copy() 
            tmp.remove_final_measurements() 
            if settings.trex: # remove trex flip
                Pq = np.flip(tmp.metadata["trex"])
                for qi,q in enumerate(qubit_indices):
                    if Pq[qi] == "X":
                        tmp.x(q)
            
            tmpinv = tmp.inverse()
            tmpinv = null_transpiler.run(tmpinv)
            tmpinv = PassManager(
                [
                    Optimize1qGatesDecomposition(     settings.backend.target.operation_names                   ),
                    
                    Optimize1qGatesSimpleCommutation( basis = \
                                                        [ x for x in settings.backend.target.operation_names ], 
                                                    run_to_completion = True                         ),
                    
                    GatesInBasis(                     basis_gates = \
                                                        [ x for x in settings.backend.operation_names ]        )
                ]
            ).run(tmpinv)
            tmp = tmp.compose(tmpinv)
            if settings.trex: # generate new trex
                num_qubits = len(qubit_indices)
                Pq = generate_x(num_qubits)
                for qi,q in enumerate(qubit_indices):
                    if Pq[qi] == "X":
                        tmp.x(q)
                tmp.metadata["trex"] = np.flip(Pq)

            # add back in measurements
            tmp.add_register(qc_t.cregs[0])
            for gate in circ:
                if gate.name == "measure":
                    gate_qubit_indices = [qc_t.qregs[0].index(i) for i in gate.qubits]
                    gate_clbit_indices = [qc_t.cregs[0].index(i) for i in gate.clbits]
                    tmp.append(
                        gate.operation, 
                        [qc_t.qregs[0][qi] for qi in gate_qubit_indices],
                        [qc_t.cregs[0][ci] for ci in gate_clbit_indices]
                    )
            
            # Combine delay gates
            tmp = combine_delays(tmp)
            
            tmp.metadata["trex"] = np.flip(Pq)
            tmp.metadata["inverse"] = True
            trans_circs += [tmp]

    return trans_circs



def em_bm_transpile_paulis(base_circ, settings, rng_seed = None, bm=False, transpiled_circ = None):
    """
    Applies DD, PT, TREX with no optimization
    """
    qc_t = base_circ.copy()
    if len(base_circ.get_instructions("measure")) == 0:
        qc_t.measure_active()
    else:
        base_circ.remove_final_measurements()

    if not bm:
        
        base_transpiler = generate_preset_pass_manager(
            optimization_level=0,
            backend = settings.backend
        )
        qc_t = base_transpiler.run(qc_t)
        
    else:
        qc_t = apply_layout(transpiled_circ, base_circ, settings.backend)

    initial_layout = qc_t.layout.initial_layout

    base_transpiler = generate_preset_pass_manager(
        optimization_level=0,
        backend = settings.backend,
        initial_layout = initial_layout
    )
    base_transpiler.layout = generate_preset_pass_manager(
        optimization_level=0,
        backend = settings.backend,
        initial_layout = initial_layout
    ).layout
    base_transpiler.routing = generate_preset_pass_manager(
        optimization_level=0,
        backend = settings.backend,
        initial_layout = initial_layout
    ).routing

    registers = get_transpiled_registers( qc_t )

    null_transpiler = generate_preset_pass_manager(0,backend = settings.backend)

    for register_tmp in registers:
        if(register_tmp.name == 'ancilla'):
            ancilla = register_tmp
        else:
            register = register_tmp

    measurements = qc_t.get_instructions("measure")
    qubits = np.array([qc_t.qregs[0].index(m.qubits[0]) for m in measurements])
    clbit_indices = np.array([qc_t.cregs[0].index(m.clbits[0]) for m in measurements])
    clbits = [qc_t.clbits[i] for i in clbit_indices]
    argsort = np.argsort(clbit_indices)
    clbit_indices = np.sort(clbit_indices)
    qubit_indices = qubits[argsort]
    qubits = [qc_t.qregs[0][qi] for i,qi in enumerate(qubit_indices)]

    trans_circs = []

    for l in settings.zne_levels:
        optimizer = em_transpile(settings,zne_level=l,rng_seed = rng_seed, optimize_1q=False)
        if( settings.trex ):
            if l == 1:
                trans_calibration_circs = setup_blank_trex( settings, qc_t )
                for i, circ in enumerate(trans_calibration_circs):
                    trans_circs += [ circ ]
            
            # generate settings.ncirc number of trex-ed circuits, i.e. with I/X strings on end
            circs, Pqs = trex( 
                settings,
                base_circ, 
                register
            )
        
        else:
            circs = [base_circ.copy() for i in range(settings.ncirc)]
        
        for circ_i, circ in enumerate( circs ):
                circ.measure_active()
                qc = QuantumCircuit(register,ancilla,qc_t.cregs[0])
                for gate in circ:
                    if gate.name == "measure":
                        gate_qubit_indices = [register.index(i) for i in gate.qubits]
                        gate_clbit_indices = [qc_t.cregs[0].index(i) for i in gate.clbits]
                        qc.append(
                            gate.operation, 
                            [register[qi] for qi in gate_qubit_indices],
                            [qc_t.cregs[0][ci] for ci in gate_clbit_indices]
                        )
                    else:        
                        gate_qubit_indices = [register.index(i) for i in gate.qubits]
                        qc.append(
                            gate.operation,
                            [register[qi] for qi in gate_qubit_indices]
                        )
                
                qc = base_transpiler.run(qc)
                qc = optimizer.post_optimization.run(qc)
                qc = optimizer.scheduling.run(qc)
                qc = null_transpiler.run(qc)
                
                qc.metadata["trex"] = Pqs[circ_i]
                qc.metadata["zne_level"] = l
                if not bm:
                    qc.metadata["circuit_type"] = "app_" + str(circ_i)
                else:
                    qc.metadata["circuit_type"] = "bm_" + str(circ_i)
                trans_circs += [qc]

    if settings.izne:
        for circ in trans_circs[settings.ncirc:]:
            tmp = circ.copy() 
            tmp.remove_final_measurements() 
            if settings.trex: # remove trex flip
                Pq = np.flip(tmp.metadata["trex"])
                for qi,q in enumerate(qubit_indices):
                    if Pq[qi] == "X":
                        tmp.x(q)
            
            tmpinv = tmp.inverse()
            tmpinv = null_transpiler.run(tmpinv)
            tmpinv = PassManager(
                [
                    Optimize1qGatesDecomposition(     settings.backend.target.operation_names                   ),
                    
                    Optimize1qGatesSimpleCommutation( basis = \
                                                        [ x for x in settings.backend.target.operation_names ], 
                                                    run_to_completion = True                         ),
                    
                    GatesInBasis(                     basis_gates = \
                                                        [ x for x in settings.backend.operation_names ]        )
                ]
            ).run(tmpinv)
            tmp = tmp.compose(tmpinv)
            if settings.trex: # generate new trex
                num_qubits = len(qubit_indices)
                Pq = generate_x(num_qubits)
                for qi,q in enumerate(qubit_indices):
                    if Pq[qi] == "X":
                        tmp.x(q)
                tmp.metadata["trex"] = np.flip(Pq)

            # add back in measurements
            tmp.add_register(qc_t.cregs[0])
            for gate in circ:
                if gate.name == "measure":
                    gate_qubit_indices = [qc_t.qregs[0].index(i) for i in gate.qubits]
                    gate_clbit_indices = [qc_t.cregs[0].index(i) for i in gate.clbits]
                    tmp.append(
                        gate.operation, 
                        [qc_t.qregs[0][qi] for qi in gate_qubit_indices],
                        [qc_t.cregs[0][ci] for ci in gate_clbit_indices]
                    )
            
            # Combine delay gates
            tmp = combine_delays(tmp)
            
            tmp.metadata["trex"] = np.flip(Pq)
            tmp.metadata["inverse"] = True
            trans_circs += [tmp]

    return trans_circs