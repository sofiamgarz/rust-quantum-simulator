// Quantum teleportation with deferred measurement: the corrections are
// controlled gates instead of classically controlled ones, which gives the
// same statistics (the principle of deferred measurement).
// Alice's qubit 0 is prepared in ry(1.1)|0>; after teleportation qubit 2
// holds it, so P(c2 = 1) = sin^2(0.55) = 0.272.
OPENQASM 2.0;
include "qelib1.inc";
qreg q[3];
creg c[3];
ry(1.1) q[0];
h q[1];
cx q[1],q[2];
cx q[0],q[1];
h q[0];
cx q[1],q[2];
cz q[0],q[2];
measure q -> c;
