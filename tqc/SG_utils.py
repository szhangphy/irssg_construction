import numpy as np


def identify_SG_lattice(gid):
    # identify Bravais lattice for a given sg, return: Brav_latt
    SGTricP = [1, 2]
    SGMonoP = [3, 4, 6, 7, 10, 11, 13, 14]
    SGMonoB = [5, 8, 9, 12, 15]
    SGOrthP = [16, 17, 18, 19, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 47,
               48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62]
    SGOrthB1 = [20, 21, 35, 36, 37, 63, 64, 65, 66, 67, 68]
    SGOrthB2 = [38, 39, 40, 41]
    SGOrthF = [22, 42, 43, 69, 70]
    SGOrthI = [23, 24, 44, 45, 46, 71, 72, 73, 74]
    SGTetrP = [75, 76, 77, 78, 81, 83, 84, 85, 86, 89, 90, 91, 92, 93, 94,
               95, 96, 99, 100, 101, 102, 103, 104, 105, 106, 111, 112,
               113, 114, 115, 116, 117, 118, 123, 124, 125, 126, 127,
               128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138]
    SGTetrI = [79, 80, 82, 87, 88, 97, 98, 107, 108, 109, 110, 119, 120,
               121, 122, 139, 140, 141, 142]
    SGTrigP = [146, 148, 155, 160, 161, 166, 167]
    SGHexaP = [143, 144, 145, 147, 149, 150, 151, 152, 153, 154, 156,
               157, 158, 159, 162, 163, 164, 165, 168, 169, 170, 171,
               172, 173, 174, 175, 176, 177, 178, 179, 180, 181, 182,
               183, 184, 185, 186, 187, 188, 189, 190, 191, 192, 193, 194]
    SGCubcP = [195, 198, 200, 201, 205, 207, 208, 212, 213, 215, 218,
               221, 222, 223, 224]
    SGCubcF = [196, 202, 203, 209, 210, 216, 219, 225, 226, 227, 228]
    SGCubcI = [197, 199, 204, 206, 211, 214, 217, 220, 229, 230]

    # each row of prim_vec is a primitive base vector, and each column of prim_vec^-1 is a primitive base vec of BZ.
    if gid in SGTricP + SGMonoP + SGOrthP + SGTetrP + SGHexaP + SGCubcP:
        latt = 'P'
        prim_vec = np.array([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
    elif gid in SGMonoB + SGOrthB1:
        latt = 'B'
        prim_vec = np.array([[1. / 2, -1. / 2, 0.], [1. / 2, 1. / 2, 0.], [0., 0., 1.]])
    elif gid in SGOrthB2:
        latt = 'B2'
        prim_vec = np.array([[1., 0., 0.], [0., 1. / 2, 1. / 2], [0., -1. / 2, 1. / 2]])
    elif gid in SGOrthI + SGTetrI + SGCubcI:
        latt = 'I'
        prim_vec = np.array([[-1. / 2, 1. / 2, 1. / 2], [1. / 2, -1. / 2, 1. / 2], [1. / 2, 1. / 2, -1. / 2]])
    elif gid in SGOrthF + SGCubcF:
        latt = 'F'
        prim_vec = np.array([[0., 1. / 2, 1. / 2], [1. / 2, 0., 1. / 2], [1. / 2, 1. / 2, 0.]])
    elif gid in SGTrigP:
        latt = 'R'
        prim_vec = np.array([[2. / 3, 1. / 3, 1. / 3], [-1. / 3, 1. / 3, 1. / 3], [-1. / 3, -2. / 3, 1. / 3]])
    else:
        raise ValueError('Wrong gid!', gid)
    # return transposed prim_vec, i.e., each col a prim vector
    return latt, prim_vec.T
