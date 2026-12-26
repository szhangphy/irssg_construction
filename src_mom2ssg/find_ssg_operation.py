from .small_func import *
from .eqvpg2label import get_std_pg
from pymatgen.core import Molecule
from pymatgen.symmetry.analyzer import PointGroupAnalyzer
import numpy as np
from numpy.linalg import norm, inv, det
from spglib import *

def generate_coord(rot_list, tau_list):
    """
    Generate coordinate list using symmetry operations {R|t}.
    
    Applies rotation matrices and translation vectors to generic test points
    to generate a complete set of equivalent positions.
    
    Args:
        rot_list: List of 3x3 rotation matrices
        tau_list: List of 3-element translation vectors
        
    Returns:
        list: List of generated 3D coordinates
    """
    gen_pts = [np.array([0.1722, 0.6933, 0.9344]), np.array([0.8399, 0.5677, 0.0655]), np.array([0.1234, 0.4567, 0.0876]), np.array([0.2468, 0.5721, 0.7834])]
    pos_list = []
    for R, t in zip(rot_list, tau_list):
        for p in gen_pts:
            pos_list.append(R @ p + t)
    return pos_list

def findQlabel(rot_list):
    """
    Find point group label from rotation matrices using molecular symmetry analysis.
    
    Args:
        rot_list: List of 3x3 rotation matrices
        
    Returns:
        str: Schoenflies point group symbol
    """
    rot_list = unique_matrix(rot_list)
    coord = [[0, 0, 0]]
    elements = ['C']
    gen_pts = [np.array([0.1722, 0.6933, 0.9344]), np.array([0.8399, 0.5677, 0.0655]), np.array([0.1234, 0.4567, 0.0876]), np.array([0.2468, 0.5721, 0.7834])]
    for R in rot_list:
        for p in gen_pts:
            coord.append((R @ p.T).T)
            elements.append('H')
    mol = Molecule(elements, coord)
    try:
        point_group = PointGroupAnalyzer(mol, tolerance=0.01, eigen_tolerance=0.01, matrix_tolerance=0.01)
    except:
        point_group = PointGroupAnalyzer(mol, tolerance=0.01, eigen_tolerance=0.01)
    return point_group.sch_symbol

def findQ(cell, tolm=0.01):
    dim = findDimension(cell, tolm=0.01)
    mag = cell[3].copy()
    numbers = cell[2].copy()
    elements = []
    coord = []
    num = np.size(numbers, 0)
    for at in range(num):
        if not identity_vec(mag[at], [0, 0, 0]):
            coord.append(mag[at])
    coord.append(np.array([0.0, 0.0, 0.0]))
    tol_mag = 0.01
    coord = np.array(coord)
    rounded_coord = np.round(coord / tol_mag) * tol_mag
    unique_coord, indices = np.unique(rounded_coord, axis=0, return_index=True)
    coord = coord[sorted(indices)]
    num_uni = np.size(coord, axis=0)
    for i in range(num_uni):
        elements.append('H')
    mol = Molecule(elements, coord)
    moment_scale = max((np.linalg.norm(v) for v in coord))
    eigen_tol = moment_scale * tolm
    try:
        point_group = PointGroupAnalyzer(mol, tolerance=0.01, eigen_tolerance=0.01, matrix_tolerance=0.01)
    except:
        point_group = PointGroupAnalyzer(mol, tolerance=0.01, eigen_tolerance=0.01)
    op = point_group.get_symmetry_operations()
    op_list = []
    for i in op:
        op_list.append(i.rotation_matrix)
    label = point_group.sch_symbol
    E3 = np.eye(3)
    if dim == 2 or 3:
        return op_list
    else:
        return [E3, -E3]

def findG(cell, tol):
    """
    Find non-magnetic space group information.
    
    Args:
        cell: Tuple of (lattice, positions, numbers, magmoms)
        tol: Tolerance for symmetry analysis
        
    Returns:
        list: [Gnum, rots, trans, supercell_multiple]
            - Gnum: Space group number
            - rots: Rotation matrices
            - trans: Translation vectors  
            - supercell_multiple: Volume ratio relative to primitive cell
    """
    cellG = (cell[0].copy(), cell[1].copy(), cell[2].copy())
    Gnum = get_spacegroup(cellG)
    Gop = get_symmetry(cellG, symprec=0.01)
    dataset = get_symmetry_dataset(cellG, symprec=0.01)
    supercell_multiple = abs(det(dataset['transformation_matrix']))
    return [Gnum, Gop['rotations'], Gop['translations'], supercell_multiple]

def change_shift(shift_orignal, sg):
    shift = np.zeros(3)
    if sg in [48, 86, 126, 210]:
        shift = np.array([-0.25, -0.25, -0.25])
    elif sg in [70, 201]:
        shift = np.array([-0.375, -0.375, -0.375])
    elif sg in [85, 129, 130]:
        shift = np.array([0.25, -0.25, 0])
    elif sg in [50, 59, 125]:
        shift = np.array([-0.25, -0.25, 0])
    elif sg in [133, 134, 137]:
        shift = np.array([0.25, -0.25, 0.25])
    elif sg in [141, 142]:
        shift = np.array([0.5, 0.25, 0.125])
    elif sg == 68:
        shift = np.array([0, -0.25, 0.25])
    elif sg == 88:
        shift = np.array([0, 0.25, 0.125])
    elif sg == 138:
        shift = np.array([0.25, -0.25, -0.25])
    elif sg in [222, 224]:
        shift = np.array([0.25, 0.25, 0.25])
    elif sg == 227:
        shift = np.array([0.125, 0.125, 0.125])
    else:
        shift = 0
    out = shift_orignal - shift
    return out

def findH(cell, tol):
    """
    Find the pure lattice space group number by grouping atoms with identical magnetic moments.
    
    Args:
        cell: Tuple of (lattice, positions, numbers, magmoms)
        tol: Tolerance for magnetic moment comparison
        
    Returns:
        list: [H_number, Hrot, Htran]
            - H_number: Pure lattice space group number
            - Hrot: Rotation matrices
            - Htran: Translation vectors
    """
    lattice, position, numbers, mag = cell
    lattice = lattice.copy()
    position = position.copy()
    numbers = numbers.copy()
    mag = mag.copy()
    num_atom = len(numbers)
    new_numbers = []
    numbers_basket = []
    mag_basket = []
    num_list = []
    num = 1
    for at in range(num_atom):
        if at == 0:
            numbers_basket.append(numbers[at])
            mag_basket.append(mag[at])
            new_numbers.append(1)
            num_list.append(1)
            num += 1
        else:
            found_match = False
            for i in range(len(numbers_basket)):
                if numbers[at] == numbers_basket[i] and identity_vec(mag[at], mag_basket[i], tol):
                    new_numbers.append(num_list[i])
                    found_match = True
                    break
            if not found_match:
                numbers_basket.append(numbers[at])
                mag_basket.append(mag[at])
                new_numbers.append(num)
                num_list.append(num)
                num += 1
    cellH = (lattice, position, new_numbers)
    H_dataset = get_symmetry_dataset(cellH, symprec=0.01)
    H_number = H_dataset['number']
    Hrot = H_dataset['rotations']
    Htran = H_dataset['translations']
    pos_gen = generate_coord(Hrot, Htran)
    numbers = np.arange(4).tolist() * len(Hrot)
    cellH_new = (lattice, pos_gen, numbers)
    H_dataset = get_symmetry_dataset(cellH_new, symprec=0.01)
    H_number = H_dataset['number']
    return [H_number, Hrot, Htran]

def findH_v2(out_spin, rot, tau, cell):
    lattice = cell[0].copy()
    rot_list = []
    tau_list = []
    for cnt, spin in enumerate(out_spin):
        if np.max(np.abs(spin - np.eye(3))) < 1e-4:
            rot_list.append(rot[cnt])
            tau_list.append(tau[cnt])
    position = generate_coord(rot_list, tau_list)
    numbers = np.arange(4).tolist() * np.size(rot_list, axis=0)
    cellH = (lattice, position, numbers)
    dataset = get_symmetry_dataset(cellH, symprec=0.01)
    Gnum = int(dataset['number'])
    return [Gnum, rot_list, tau_list]

def std_cell(cell):

    def position_and_magmom(positions, magmoms):
        assert np.size(positions) == np.size(magmoms)
        num_atom = np.size(positions, 0)
        pos_mag = np.zeros((num_atom, 6))
        pos_mag[:, 0:3] = positions
        pos_mag[:, 3:] = magmoms
        return pos_mag

    def mod_pos(cell):
        lattice = cell[0].copy()
        position = cell[1].copy()
        numbers = cell[2].copy()
        mag = cell[3].copy()
        pos_mag = position_and_magmom(position, mag)
        num_atom = np.size(position, 0)
        poss = []
        for at in range(num_atom):
            pos = position[at]
            mod_position = [(pos[0] + 1e-06) % 1, (pos[1] + 1e-06) % 1, (pos[2] + 1e-06) % 1]
            poss.append(mod_position)
        poss = np.array(poss)
        cell_new = (lattice, poss, numbers, mag)
        return cell_new

    def get_deg(numbers):
        unique_numbers = sorted(set(numbers))
        num_deg = []
        number_ar = np.array(numbers)
        for n in unique_numbers:
            num_deg.append(len(np.nonzero(number_ar == n)[0]))
        return num_deg
    cell = mod_pos(cell)
    lattice = cell[0].copy()
    position = cell[1].copy()
    numbers = cell[2].copy()
    mag = cell[3].copy()
    pos_mag = position_and_magmom(position, mag)
    unique_numbers = sorted(set(numbers))
    sorted_positions = []
    sorted_magmoms = []
    sorted_numbers = []
    for atomic_num in unique_numbers:
        indices = [i for i, num in enumerate(numbers) if num == atomic_num]
        atom_positions = position[indices]
        if isinstance(mag, list):
            atom_magmoms = np.array([mag[i] for i in indices])
        else:
            atom_magmoms = mag[indices]
        atom_pos_mag = position_and_magmom(atom_positions, atom_magmoms)
        sorted_atom_pos_mag = sort_array(atom_pos_mag)
        sorted_positions.extend(sorted_atom_pos_mag[:, 0:3])
        sorted_magmoms.extend(sorted_atom_pos_mag[:, 3:])
        sorted_numbers.extend([atomic_num] * len(indices))
    sorted_positions = np.array(sorted_positions)
    sorted_magmoms = np.array(sorted_magmoms)
    sorted_numbers = np.array(sorted_numbers)
    cell_standard = (lattice, sorted_positions, sorted_numbers, sorted_magmoms)
    return cell_standard

def findGnum(rot_list, trans_list, lattice):
    """
    Find space group number and transformation information from symmetry operations.
    
    Args:
        rot_list: List of rotation matrices
        trans_list: List of translation vectors
        lattice: Lattice vectors (3x3 matrix)
        
    Returns:
        list: [Gnum, transform_matrix, shift]
            - Gnum: Space group number
            - transform_matrix: Transformation matrix to standard setting
            - shift: Origin shift vector
    """
    position = generate_coord(rot_list, trans_list)
    numbers = np.arange(4).tolist() * np.size(rot_list, axis=0)
    cellG = (lattice, position, numbers)
    dataset = get_symmetry_dataset(cellG, symprec=0.01)
    Gnum = int(dataset['number'])
    transform_matrix = dataset['transformation_matrix']
    shift = change_shift(dataset['origin_shift'], Gnum)
    return [Gnum, transform_matrix, shift]

def identity_cell(cell1, cell2, tolm=0.01, tolp=0.01):
    from .magnetic_integrity import same_cell
    if tolm > 0.01 or tolp > 0.01:
        raise ValueError('Strict atom/moment mapping tolerance required')
    return same_cell(cell1, cell2, tolm, tolp)

def twoD2threeD(cell):
    lattice = cell[0].copy()
    position = cell[1].copy()
    numbers = cell[2].copy()
    mag = cell[3].copy()
    nonzero = []
    for m in mag:
        if not identity_vec(m, [0, 0, 0]):
            nonzero.append(m)
    nonzero = unique_matrix(nonzero)
    assert np.size(nonzero, axis=0) > 1
    for i in nonzero[1:]:
        p_vec = np.cross(nonzero[0], i)
        if not identity_vec(p_vec, [0, 0, 0]):
            p_vec = p_vec * norm(i) / norm(p_vec)
            break
    mag_new = []
    for m in mag:
        mag_new.append(m + p_vec)
    cell_new = (lattice, position, numbers, mag_new)
    return cell_new

from .spatial import findAllOp
findAllOp_v2=findAllOp

def is_eigenvector_o3(A, v, tol=0.01):
    """
    A: 3x3 O(3) matrix (orthogonal), v: unit vector.
    Return (ok, lam) where ok means Av ≈ lam v, lam should be ≈ ±1.
    """
    A = np.asarray(A, dtype=float)
    v = np.asarray(v, dtype=float)
    w = A @ v
    lam = float(v @ w)
    ok = np.linalg.norm(w - lam * v) <= tol and min(abs(lam - 1), abs(lam + 1)) <= 10 * tol
    return (ok, lam)

def crystal_Cnm_from_R_axis(R, n_axis, n_candidates=(1, 2, 3, 4, 6), tol_deg=0.01):
    """
    R: 3x3 SO(3) rotation matrix
    n_axis: unit axis (oriented)
    returns (n, m, theta_deg, err_deg). If no match within tol_deg, returns None.
    """
    R = np.asarray(R, dtype=float)
    n_axis = np.asarray(n_axis, dtype=float)
    cos_th = (np.trace(R) - 1.0) / 2.0
    cos_th = float(np.clip(cos_th, -1.0, 1.0))
    k = 0.5 * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    sin_th = float(k @ n_axis)
    th = float(np.arctan2(sin_th, cos_th))
    if th < 0:
        th += 2 * np.pi
    best = None
    for n in n_candidates:
        m = int(np.round(th * n / (2 * np.pi))) % n
        th0 = 2 * np.pi * m / n
        d = abs(th - th0)
        d = min(d, 2 * np.pi - d)
        d_deg = d * 180 / np.pi
        if best is None or d_deg < best[3]:
            best = (n, m, th * 180 / np.pi, d_deg)
    return best if best[3] <= tol_deg else None

def Cnm_tex(n, m):
    return f"C_{n}z'^{m}"

def get_msg_operation(cell, operation, mag, tolm=0.01, tol=0.01):
    dim = operation['dimension'] if 'dimension' in operation else findDimension(cell, tolm=tolm)
    msg_operation = {'spin': [], 'RotC': [], 'TauC': []}
    ssg_in_msg = []
    lattice = np.asarray(cell[0], dtype=float)
    L = lattice.T
    L_inv = np.linalg.inv(L)
    for spin, rot, tau in zip(operation['spin'], operation['RotC'], operation['TauC']):
        spin_so3 = spin / np.linalg.det(spin)
        spin_frac = L_inv @ spin_so3 @ L
        rot_so3 = rot / np.linalg.det(rot)
        is_match = np.allclose(spin_frac, rot_so3, atol=1e-4, rtol=0)
        if is_match:
            msg_operation['spin'].append(spin)
            msg_operation['RotC'].append(rot)
            msg_operation['TauC'].append(tau)
            ssg_in_msg.append('E')
        elif dim == 2:
            spin_rot_inv = np.linalg.inv(spin_frac) @ rot_so3
            normal_vector = generate_normal_vector(mag, tolm=tolm)
            spin_only_Mz_O3 = axis_angle_to_so3_scipy(normal_vector, np.pi) * -1
            spin_only_Mz_so3 = spin_only_Mz_O3 / np.linalg.det(spin_only_Mz_O3)
            spin_only_Mz_frac = L_inv @ spin_only_Mz_so3 @ L
            is_match = np.allclose(spin_only_Mz_frac, spin_rot_inv, atol=1e-4, rtol=0)
            if is_match:
                msg_operation['spin'].append(spin @ spin_only_Mz_O3)
                msg_operation['RotC'].append(rot)
                msg_operation['TauC'].append(tau)
                ssg_in_msg.append("Mz'")
            else:
                ssg_in_msg.append('')
            continue
        elif dim == 1:
            spin_rot_inv = np.linalg.inv(spin_frac) @ rot_so3
            normal_vector = line_normal_vector(mag, tolm=tolm)
            is_match, lam = is_eigenvector_o3(L @ spin_rot_inv @ L_inv, normal_vector, 1e-4)
            if lam > 0:
                lam = 1
            else:
                lam = -1
            if is_match:
                msg_operation['spin'].append(lam * spin @ L @ spin_rot_inv @ L_inv)
                msg_operation['RotC'].append(rot)
                msg_operation['TauC'].append(tau)
                if lam > 0:
                    ssg_in_msg.append("Cz'")
                else:
                    ssg_in_msg.append("Mx'Cz'")
            else:
                ssg_in_msg.append('')
            continue
        else:
            ssg_in_msg.append('')
    return (msg_operation, ssg_in_msg)
