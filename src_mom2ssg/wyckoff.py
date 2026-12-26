import numpy as np

def wrap01(f):
    f = np.asarray(f, float)
    return f - np.floor(f)

def get_swyckoff(cell, operations, tol=0.01, enforce_spin_invariance=False):
    from .magnetic_integrity import source_wyckoff
    return source_wyckoff(cell, operations, tol, enforce_spin_invariance)

def output_wyckoff(cell, wyckoff, filename='swyckoff.out'):
    elements = cell[3]
    with open(filename, 'w') as f:
        for element_id, wyckoff_dict in wyckoff.items():
            element = elements[element_id - 1]
            for data in wyckoff_dict.values():
                for i in range(len(data['position'])):
                    if i == 0:
                        f.write(f"{len(data['position']):5d} {element:>5}   ")
                    else:
                        f.write('              ')
                    f.write(f" {data['position'][i][0]:>12.6f}   {data['position'][i][1]:>12.6f}   {data['position'][i][2]:>12.6f}   {data['magmom'][i][0]:>12.6f}   {data['magmom'][i][1]:>12.6f}   {data['magmom'][i][2]:>12.6f}\n")
