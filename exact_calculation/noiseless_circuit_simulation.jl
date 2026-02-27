# run the first time
# using Pkg; Pkg.add("ITensors"); Pkg.add("ITensorMPS"); Pkg.add("PyPlot")
# ENV["PYTHON"] = "/path/to/python/for/qiskit/" # for windows raw"\part1\part2\etc"
# Pkg.add("PyCall"); # maybe also Pkg.build("PyCall")
using Pkg
pkg"activate ."
include("CallQiskit.jl")
using .CallQiskit
using ITensors, ITensorMPS, PyPlot


function invertLayout(layout)
    inversion = Dict()
    for i in layout
        items = findall(x->x==i,layout)
        if length(items) > 1
            error("Layout not unique!")
        else
            inversion[i] = items[1]
        end
    end
    return inversion
end
function get_logical_from_physical(physical_qubits, layout)
    physical2logical = invertLayout(layout)
    # put Integer into vector
    physical_qubits isa Int ? physical_qubits = [physical_qubits] : nothing
    logical_qubits = [physical2logical[i] for i in physical_qubits]
    return logical_qubits
end

circuit_layers = 10
nq = N = 10
tx = -π/8; tzz = -π/2
pr = true; nm = true
cutoff = 1e-8
#layout, noise_model, circ_rounds, BM_rounds, BM_strings = return_layers(nq, circuit_layers, tx, tzz, use_pauli_rots = pr, use_noise_model = nm);
#trotter_layer = 2
#circ = circ_rounds[trotter_layer]

#layout, circ = load_circuit("./submitted/100q/job_data/16.qasm")
layout, trans_circs, trex_flips = generate_layers(nq, circuit_layers, tx, tzz, nothing, use_pauli_rots=false, mps_sim = true)
N = length(layout)
pygui(true)

register = siteinds("Qubit",N)

psi = MPS(register,["0" for i in 1:N])

circ = trans_circs[4]
for (layer_i, layer) in enumerate(circ)
    layerOp = ITensor[]
    for (gate_i, gate) in enumerate(layer)
        name = gate[1]
        if name == "rz"
            phi = gate[3][1]
            if phi == 0
                continue
            end
            qi = get_logical_from_physical(gate[2], layout)
            Rz = exp( -(1im/2) * phi * op("Z", register[qi]) )
            push!(layerOp,Rz)
        elseif name == "sx"
            qi = get_logical_from_physical(gate[2], layout)
            SX = op("√X",register[qi])
            push!(layerOp,SX)
        elseif name == "x"
            if gate[2] in layout
                qi = get_logical_from_physical(gate[2], layout)
                X = op("X",register[qi])
                push!(layerOp,X)
            end
        elseif name == "cz"
            qi,qj = get_logical_from_physical(gate[2], layout)
            CZ = op("CZ",register[qi],register[qj])
            push!(layerOp,CZ)
        elseif name == "rx"
            phi = gate[3][1]
            qi = get_logical_from_physical(gate[2], layout)
            Rx = exp( -(1im/2) * phi * op("X", register[qi]) )
            push!(layerOp,Rx)
        elseif name == "delay" || name == "barrier" || name == "measure"
            continue
        else 
            error("Need to implement $(name)!")
        end
    end
    psi = apply(layerOp,psi; cutoff)
    println("$(100*layer_i/length(circ))% Done")
    println(maximum(linkdims(psi)))
end

onesite = expect(psi,"Z") 
plot(onesite)
title("Pauli Rot Circuits, 100 qubit 1D chain torino 10 layers MPS noiseless")
corr = real(correlation_matrix(psi,"Z","Z"))
imshow(corr); colorbar()

connect = corr - onesite*onesite'
imshow(connect);colorbar()



rx = ITensor[]
for qi in 1:N 
    RX = exp( -(1im/2) * tx * op("X",register[qi]))
    push!(rx,RX)
end
zze = ITensor[]
zzo = ITensor[]
for i in 1:2:N
    zz = op("Z",register[i])*op("Z",register[i+1])
    RZZ = exp(-(1im/2)*tz*zz)
    push!(zze,RZZ)
end
for i in 2:2:N-1
    zz = op("Z",register[i])*op("Z",register[i+1])
    RZZ = exp(-(1im/2)*tz*zz)
    push!(zzo,RZZ)
end

maxdim = 2^10
cutoff = 1e-10
for i in 1:nl
    psi = apply(rx,psi; cutoff )
    psi = apply(zze,psi;cutoff )
    psi = apply(zzo,psi;cutoff )
    println(i)
end

onesite = expect(psi,"Z") 
plot(onesite)

corr = real(correlation_matrix(psi,"Z","Z"))
imshow(corr); colorbar()

connect = corr - onesite*onesite'
imshow(connect);colorbar()