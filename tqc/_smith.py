"""Use SymPy's native API where available and its identical algorithm on 3.8."""
import sys

if sys.version_info >= (3, 9):
    from sympy.matrices.normalforms import smith_normal_decomp
    from sympy.polys.matrices.normalforms import smith_normal_decomp as domain_smith
else:
    from sympy.polys.matrices import DomainMatrix
    from ._sympy114 import smith_normal_decomp as domain_smith

    def smith_normal_decomp(matrix, domain=None):
        data = DomainMatrix.from_Matrix(matrix)
        if domain is not None:
            data = data.convert_to(domain)
        return tuple(part.to_Matrix() for part in domain_smith(data))
