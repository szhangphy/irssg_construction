"""Read the pre-SCF NSOC structure without changing sites, moments or order."""
import re
import numpy as np
from pymatgen.io.vasp.inputs import Poscar,Incar
from pymatgen.electronic_structure.core import Magmom

def initial_cell(poscar,incar):
    struct=Poscar.from_str(poscar,read_velocities=False).structure
    x=struct.frac_coords
    z=struct.atomic_numbers
    lines=re.sub(r'\\[ \t]*\r?\n',' ',incar)
    lines=re.sub(r"(?m)[#!].*$",'',lines).replace(';','\n')
    fields=re.findall(r'(?mi)^\s*MAGMOM\s*=([^\n]+)',lines)
    if len(fields)!=1:raise ValueError('Expected one MAGMOM field')
    # Numeric exponents and repetition counts must stay separate.
    values=[]
    for token in fields[0].replace(',',' ').split():
        count,sep,value=token.rpartition('*')
        nrepeat=int(count) if sep else 1
        if not 0<nrepeat<=3*len(x):raise ValueError('Bad multiplicity')
        values.extend([float(value.lower().replace('d','e'))]*nrepeat)
    inc=Incar.from_str(re.sub(r'(?mi)^\s*MAGMOM\s*=([^\n]+)','',lines))
    if inc.get('LSORBIT',False): raise ValueError('Expected pre-SCF NSOC input')
    n=len(x)
    raw=np.array(values,float).reshape(-1)
    col=not inc.get('LNONCOLLINEAR',False)
    if len(raw)!=(n if col else 3*n):raise ValueError(f'{len(raw)} moments, atoms={n}, collinear={col}')
    a=np.fromstring(str(inc.get('SAXIS','0 0 1')).replace('[','').replace(']','').replace(',',' '),sep=' ')
    if len(a)!=3 or not np.linalg.norm(a)>0: raise ValueError('Invalid SAXIS')
    spin=raw[:,None]*np.array([0.,0.,1.]) if col else raw.reshape(-1,3)
    mag=spin@np.stack([Magmom(w,saxis=a).global_moment for w in np.eye(3)])
    return (np.array(struct.lattice.matrix),x,np.asarray(z),mag)
