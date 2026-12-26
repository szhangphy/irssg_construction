import numpy as np
from math import cos, sin, acos, pi

from SG_utils import identify_SG_lattice

def get_rotation(R):
    det = np.linalg.det(R)
    tmpR = det * R
    arg = (np.trace(tmpR) - 1) / 2
    if arg > 1:
        arg = 1
    elif arg < -1:
        arg = -1
    angle = acos(arg)
    axis = np.zeros((3, 1))
    if abs(abs(angle) - pi) < 1e-4:
        for i in range(3):
            axis[i] = 1
            axis = axis + np.dot(tmpR, axis)
            if max(abs(axis)) > 1e-1:
                break
        assert max(abs(axis)) > 1e-1, 'can\'t find axis'
        axis = axis / np.linalg.norm(axis)
    elif abs(angle) > 1e-3:
        axis[0] = tmpR[2, 1] - tmpR[1, 2]
        axis[1] = tmpR[0, 2] - tmpR[2, 0]
        axis[2] = tmpR[1, 0] - tmpR[0, 1]
        axis = axis / sin(angle) / 2
    elif abs(angle) < 1e-4:
        axis[0] = 1

    return angle, axis, det
def identity_tau(tau1, tau2, supercell, gid):
    prim_vec = identify_SG_lattice(gid)[1]
    t1 = np.array([supercell[0][0], supercell[1][0], supercell[2][0]]) 
    t2 = np.array([supercell[0][1], supercell[1][1], supercell[2][1]]) 
    t3 = np.array([supercell[0][2], supercell[1][2], supercell[2][2]])
    s1 = prim_vec @ t1
    s2 = prim_vec @ t2
    s3 = prim_vec @ t3
    A = np.array([[s1[0], s2[0], s3[0]], [s1[1], s2[1], s3[1]], [s1[2], s2[2], s3[2]]])
    B = tau1 - tau2
    solve = np.linalg.solve(A, B)
    l1 = solve[0]
    l2 = solve[1]
    l3 = solve[2]
    for l in [l1, l2, l3]:
        if np.abs(l - np.round(l)) > 1e-4:
            return [False, 0, 0, 0]
    return [True, int(round(l1)), int(round(l2)), int(round(l3))]


def SU2(so3):  
    sigma0 = np.array([[1, 0], [0, 1]], dtype=complex)
    sigma1 = np.array([[0, 1], [1, 0]], dtype=complex)
    sigma2 = np.array([[0, -1j], [1j, 0]], dtype=complex)
    sigma3 = np.array([[1, 0], [0, -1]], dtype=complex)
    angle, axis, det = get_rotation(so3)
    su2 = cos(angle / 2) * sigma0 - 1j * sin(angle / 2) * (axis[0] * sigma1 + axis[1] * sigma2 + axis[2] * sigma3)
    return su2

def print_mat(mat, wfile=None, print1=True):
    dim = np.shape(mat)[0]
    len_dim = len(np.shape(mat))
    strg = ''
    if len_dim > 1:
        for row in range(dim):
            strg += '[ '
            for col in range(dim):
                num = mat[row, col]
                if abs(num) < 1e-8:
                    strg += '     0      '
                elif abs(num.real) < 1e-8:
                    strg += ' %4.3f *I ' % (num.imag)
                elif abs(num.imag) < 1e-8:
                    strg += ' %4.3f ' % (num.real)
                else:
                    strg += ' (%4.3f + %4.3f *I) ' % (num.real, num.imag)
            strg += ' ]\n'
        if print1:
            print(strg, file=wfile)
        else:
            return strg
    else:
        strg += '[ '
        for row in range(dim):
            num = mat[row]
            if abs(num) < 1e-8:
                strg += '     0      '
            elif abs(num.real) < 1e-8:
                strg += ' %4.3f *I ' % (num.imag)
            elif abs(num.imag) < 1e-8:
                strg += ' %4.3f ' % (num.real)
            else:
                strg += ' (%4.3f + %4.3f *I) ' % (num.real, num.imag)
        strg += ' ]'
        if print1:
            print(strg, file=wfile)
        else:
            return strg

def print_matlist(matlist):
    for cnt,mat in enumerate(matlist):
        print(cnt+1,':')
        print_mat(mat)


# Generic numerical probe of the regular representation's commutant.
# Use the same distribution for every matrix order. The seed only
# makes a fresh process reproducible; retries take independent draws.
_probe = np.random.default_rng(0)


def generate_random_matrix(g):
    return _probe.standard_normal((g, g)) + 1j * _probe.standard_normal((g, g))


def calculate_diagonal_sums(arr, repetitions):
    diagonal_sums = []
    current_index = 0
    diag = np.diagonal(arr)
    
    for rep in repetitions:
        diagonal_sum = np.sum(diag[current_index : current_index + rep])
        diagonal_sums.append(diagonal_sum)
        current_index += rep
        
    return diagonal_sums
def cal_repetitions(arr, tolerance):
    repetitions = []
    current_count = 1
    
    for i in range(1, len(arr)):
        if abs(arr[i] - arr[i - 1]) <= tolerance:
            current_count += 1
        else:
            repetitions.append(current_count)
            current_count = 1
    
    repetitions.append(current_count)
    return repetitions

def extract_submatrix(matrix, indices):
    indices.sort()
    submatrix = matrix[np.ix_(indices, indices)]
    return submatrix

def combine_array(nested_list):
    flat_list = [item for sublist in nested_list for item in sublist]
    return flat_list


if __name__ == '__main__':
    C2x = np.array([[1,0,0],[0,-1,0],[0,0,-1]])
    C2z = np.array([[-1,0,0],[0,-1,0],[0,0,1]])
    print(SU2(C2z))
