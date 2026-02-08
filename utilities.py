import numpy as np
import matplotlib.pyplot as plt

pauli_x = np.array([[0, 1], [1, 0]], dtype='complex')
pauli_y = np.array([[0, -1j], [1j, 0]], dtype='complex')
pauli_z = np.array([[1, 0], [0, -1]], dtype='complex')

def adj(A):
    return A.conj().T

def commutator(A, B):
    return (A @ B) - (B @ A)

def ket(v):
    return np.array(v).reshape(-1, 1)

def bra(v, conj=False):
    if not conj: return np.array(v).reshape(1, -1)
    else: return np.array(v).conj().reshape(1, -1)

def purity(rho):
    return np.trace(rho @ rho)

def schrodinger(hamiltonian):
    return lambda t, y: -1j*(hamiltonian(t) @ y)

def liouville(hamiltonian):
    return lambda t, y: -1j*commutator(hamiltonian(t), y)

def is_pure(rho):
    p = purity(rho)
    float_error_threshold = 0.000000000000001
    if np.abs(1 - p) > float_error_threshold: return False
    else: return True

def get_state(rho):
    if not is_pure(rho):
        raise("Density matrix is not pure")
    evals, evecs = np.linalg.eigh(rho)
    max_idx = np.argmax(evals)
    psi = evecs[:, max_idx]
    psi /= np.linalg.norm(psi)
    return psi

def bloch_vector(rho):
    x = np.trace(rho @ pauli_x)
    y = np.trace(rho @ pauli_y)
    z = np.trace(rho @ pauli_z)
    return np.array([x, y, z])

def plot_bloch(traj):
    fig = plt.figure(figsize=(7, 5))
    ax = fig.add_subplot(111, projection='3d')

    # sphere
    u = np.linspace(0, 2 * np.pi, 50)
    v = np.linspace(0, np.pi, 50)
    x = np.outer(np.cos(u), np.sin(v))
    y = np.outer(np.sin(u), np.sin(v))
    z = np.outer(np.ones(np.size(u)), np.cos(v))
    
    ax.plot_wireframe(x, y, z, color='gray', alpha=0.2, linewidth=0.5)
    
    theta = np.linspace(0, 2*np.pi, 100)
    
    # XY plane (equator)
    ax.plot(np.cos(theta), np.sin(theta), 0, 'k--', alpha=0.3)
    
    # XZ plane
    ax.plot(np.cos(theta), 0, np.sin(theta), 'k--', alpha=0.3)
    
    # YZ plane
    ax.plot(0, np.cos(theta), np.sin(theta), 'k--', alpha=0.3)
    
    ax.set_box_aspect([1, 1, 1])
    ax.set_xlim([-1, 1])
    ax.set_ylim([-1, 1])
    ax.set_zlim([-1, 1])
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')

    blochs = []
    for i in range(len(traj)):
        blochs.append(bloch_vector(traj[i]).real)
    blochs = np.array(blochs)
    
    ax.plot(blochs[:,0], blochs[:,1], blochs[:,2])

    plt.tight_layout()
    plt.show()