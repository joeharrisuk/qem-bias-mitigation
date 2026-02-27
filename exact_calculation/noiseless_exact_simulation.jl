using Pkg;
Pkg.add("ITensors"); Pkg.add("ITensorMPS"); Pkg.add("PyPlot")
using ITensors, ITensorMPS, PyPlot
pygui(true)

# Set parameters (number of qubits, number of layers, KI rotation angles)
N = 100
nl = 4
tx = -0.392699082; tzz = -1.57079633;


# Run TN simulation
register = siteinds("Qubit",N)

rx = ITensor[]
for qi in 1:N 
    RX = exp( -(1im/2) * tx * op("X",register[qi]))
    push!(rx,RX)
end
zze = ITensor[]
zzo = ITensor[]
for i in 1:2:N
    zz = op("Z",register[i])*op("Z",register[i+1])
    RZZ = exp(-(1im/2)*tzz*zz)
    push!(zze,RZZ)
end
for i in 2:2:N-1
    zz = op("Z",register[i])*op("Z",register[i+1])
    RZZ = exp(-(1im/2)*tzz*zz)
    push!(zzo,RZZ)
end

maxdim = 2^10
cutoff = 1e-8

global psi = MPS(register, ["0" for i in 1:N])

for i in 1:nl
    global psi = apply(rx,psi; cutoff )
    global psi = apply(zze,psi;cutoff )
    global psi = apply(zzo,psi;cutoff )
    println(i)
end

# Measure and save single and two-site expectation values

onesite = expect(psi,"Z")

io = open("ki_100_qubits_4_layers_Z.txt", "w") do io
  for x in onesite
    println(io, x)
  end
end

corr = vec(real(correlation_matrix(psi,"Z","Z")))

io = open("ki_100_qubits_4_layers_ZZ.txt", "w") do io
  for x in corr
    println(io, x)
  end
end