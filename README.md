# IRSSG

English | [简体中文](README.zh-CN.md)

IRSSG identifies the spin space group (SSG) of a magnetic structure and assigns
little-group irreducible corepresentations (coirreps) to bands from VASP or a
Wannier Hamiltonian. This source tree also includes GMTQC for computing
compatibility relations (CRs), elementary band representations (EBRs) and
symmetry indicators (SIs), and a separate workflow for classifying occupied bands.

| Starting point | Command | Result |
| --- | --- | --- |
| Magnetic structure | `irssg -ssg` | Group, operations and symmetrized structure |
| Structure in a nonstandard setting | `irssg -ssg --standardize` | Standard cell and transformation record |
| VASP wavefunctions | `irssg -pw` | Band characters and coirrep labels |
| Wannier Hamiltonian | `irssg -wann` | Band characters and coirrep labels |
| Standard SSG number | `irssg --gmtqc` | CRs, EBRs, disconnected EBRs and SI group |
| Material in the calculation cell | `irssg --tqc` | Representation tables in the material's operation order |
| Matching tables and wavefunctions | `irssg --at-filling` | Classification at the electron count in `OUTCAR` |

Use the SSG without spin-orbit coupling (SOC) and the magnetic space group
(MSG) with SOC. A group's SI group describes possible indicators. It does not
give the indicator of a particular set of occupied bands.

## Installation

The IRSSG 1.1.0rc1 build matrix targets Linux x86-64 and CPython 3.8–3.15,
including separate experimental 3.13t, 3.14t and 3.15t jobs. Check the
Actions results for available wheels. An ABI with the t suffix does not
guarantee GIL-free execution in native dependencies.
Python 3.8 uses SymPy 1.13.3 with the Smith decomposition from 1.14.0
([license](tqc/SYMPY-LICENSE.txt)). Prefer a maintained Python release.
Use a fresh virtual environment. From the root of a Git checkout or unpacked
source distribution, with a C compiler, GNU Fortran and the LAPACK and BLAS
development libraries installed:

```bash
python -m venv ../irssg-env
source ../irssg-env/bin/activate
python -m pip install .
cd ..
irssg --integrated-help
irssg --character-capabilities
```

On CPython 3.8 or 3.9, replace the install command above with
`PIP_CONSTRAINT="$PWD/build_support/legacy-constraints.txt" python -m pip install .`
for the build backend required by the older phonopy sources. On free-threaded
CPython, use `PIP_PREFER_BINARY=1 python -m pip install "pymatgen==2024.10.3" .` to avoid orjson.
On 3.13t only, add `"phonopy==4.15.0" "phonors==0.9.1"` before the final
`.` so that the Rust bindings support this ABI.
For 3.15 or free-threaded builds, install the HDF5, OpenBLAS, libxml2 and libxslt
development libraries first. These dependency instructions also apply when
replacing `.` with the path to a wheel.

Alternatively, install the matching wheel from a successful GitHub Actions
run with `python -m pip install /path/to/irssg-....whl`. The wheel includes
the native executable, Smith library and symmetry data. No separate cluster
paths or manual extraction are required. Use the `irssg` console command,
not the internal executable in the package. Run calculations outside the
checkout to avoid shadowing the installed modules.

For optional PAW characters, install `python -m pip install -r requirements-paw.txt`
from the checkout. This also installs the pinned external PyVaspWfc source.
The `all-electron` extra alone supplies ASE, not that external code.

From a Git checkout, test the installed package and the bundled examples
(the source tarball omits the large example inputs; use `--quick` there):

```bash
python -I -B -m unittest discover -s tests -v
python -I -B tests/check_install.py --full
```

The [original IRSSG repository](https://github.com/zjwang11/IRSSG) provides
the original examples and manuals. The integrated extensions require this build.

## Run an example

Start with one of the [original examples](https://github.com/zjwang11/IRSSG/tree/b6aba9ed7182d85a4e895b597c24446f93b4528b/examples).
Each archive has `ssg`, `pw` and `wann` directories with separate `input` and
`output` folders. From the directory containing the downloaded ZIP, run the
following in Bash. No VASP run is needed.

```bash
set -eu
name=KV2Se2O-collinear
work=$(mktemp -d)
python -m zipfile -e "$name.zip" "$work"
cd "$work/$name"

(cd ssg/input && irssg -ssg -c POSCAR > ssg.out)
(cd pw/input   && irssg -pw > irssg.out)
(cd wann/input && irssg -wann > irssg.out)

grep 'The SSG number' ssg/input/ssg.out
grep 'TOTAL END' pw/input/irssg.out wann/input/irssg.out
```

Set `name=Mn3Sn-coplanar` to run the other archive in a fresh directory.
The band examples above use the supplied `ssg.data`. To test the entire
workflow with the operation file produced from `POSCAR`, continue in the
same shell:

```bash
mkdir pw-new wann-new
cp ssg/input/ssg.data pw/input/OUTCAR pw/input/WAVECAR pw-new/
cp ssg/input/ssg.data wann/input/tbbox.in wann/input/*_hr.dat wann-new/
(cd pw-new   && irssg -pw > irssg.out)
(cd wann-new && irssg -wann > irssg.out)
```

| Example | Magnetic order | Expected SSG | PW k points | Wannier k points |
| --- | --- | --- | ---: | ---: |
| KV₂Se₂O | Collinear | `123.1.2.7.L` | 2 | 2 |
| Mn₃Sn | Coplanar | `194.1.6.1.P` | 4 | 4 |

`TOTAL END` marks completion, not an assignment for every band. `??` denotes
an unassigned block. Some are present in the archived outputs. At X in
KV₂Se₂O, the old reference uses the spin-up phase for spin-down states.
For the pure spin rotation by π about z, the spinor matrix is diag(−i,+i).
The present spin-down labels therefore differ from that reference.
Compare the k point, spin channel, band range and characters, not just label
numbers. These archives are band examples, not complete filling calculations.

## Structures and standardization

Run each command in a clean working directory. The original commands write
fixed filenames and can reuse operation files already present.

```bash
irssg -ssg -c POSCAR > ssg.out
```

Use a magnetic `POSCAR` or a `.mcif` file. In a magnetic `POSCAR`, append
the Cartesian moment components in μB to the atomic coordinates. For example,
a line under `Direct` can be

```text
0.838800  0.677600  0.250000    1.5000  2.5981  0.0000
```

Only the first three values are fractional. Omitted moments are zero.
`--tolerance` and `--magtolerance` set the spatial and moment matching
tolerances, respectively. Both default to `1e-4` in this build.

| Command or file | Purpose |
| --- | --- |
| `irssg -ssg -c POSCAR --identify-only` | Print the group and identification checks as JSON. |
| `irssg -ssg -c POSCAR --standardize` | Write `SPOSCAR`, `SPOSCAR.spinnorot` and `standardization.json`. |
| `irssg -ssg -c SPOSCAR --identify-only` | Check the group after standardization. |
| `ssg.out` | Redirected log of a normal `-ssg` run, including the group symbol and operations. |
| `ssg.data`, `msg.data` | Binary operation files for the SSG and MSG workflows, respectively. |
| `POSCAR.symm` | Symmetrized structure, distinct from the standardized cell. |

Equivalent Hermann–Mauguin settings (e.g. 312 and 321) map to the same point-group type. Use Schoenflies notation for non-crystallographic spin groups to avoid ambiguous numeric labels.

For identification or standardization, `--incar INCAR` supplies the initial
moments from a matching NSOC setup. Do not pair operations from a standardized
cell with wavefunctions calculated in a different basis.

## Band coirreps

| Mode | Files in the working directory |
| --- | --- |
| `-pw` | `OUTCAR`, `WAVECAR` and the matching `ssg.data` (NSOC) or `msg.data` (SOC). |
| `-wann` | `tbbox.in`, the Hamiltonian files named in it, and the matching operation file. |

For `-pw`, `LSORBIT = T` in `OUTCAR` selects MSG mode. For SOC Wannier data,
use `-wann -so` with `soc = T` in `tbbox.in` and `msg.data` in a fresh directory.
For a single Hamiltonian use `hr_name`; for separate collinear spin channels
use `spinpol = True`, `hr_name_up` and `hr_name_dn`. Match the projection order,
spin ordering, lattice and k path to the model. See the
[manual](https://github.com/zjwang11/IRSSG/blob/main/irssg_manual.pdf)
for the full `tbbox.in` format.

```bash
irssg -pw -nk 1 2 -nb 1 20 -tolE 0.001 > irssg.out
```

`-nk` and `-nb` select inclusive k-point and band index ranges starting at 1.
`-tolE` is the energy grouping tolerance in eV for band reporting. It is
**not** the filling criterion. The same range options apply to `-wann`.

- `irssg.out`: redirected output with little groups, character tables and band labels.
- `fort.180`: band characters for the listed unitary operations.
- `chart.dat`: little-group and compatibility information.

The PW default is `--character-wavefunction pseudo`. The optional
`all-electron` path adds PAW one-centre overlap corrections. It requires the
dependencies in `requirements-paw.txt`, a supported spinor `WAVECAR`,
`LREAL = F` in the actual calculation, and matching `INCAR`, `POSCAR` and
`POTCAR`. It is not a Wannier or scalar `ISPIN=2` mode.

### Legacy binary operation files

For an old NSOC calculation, start in a fresh directory with `irssg.in`,
`OUTCAR` and `WAVECAR` and run `irssg -pw`. No `POSCAR` is needed.
The same fallback works for `-wann` with its usual Hamiltonian inputs.
If `ssg.data` is absent and no structure arguments are supplied, the CLI
reads the native binary stream beginning with the SSG serial length and
serial. It validates the record sizes, prepends the SSG tag and parent
space-group number and creates `ssg.data` without rewriting `irssg.in`.
An existing `ssg.data` takes precedence. A malformed legacy input stops
the run. This fallback does not supply SOC/MSG operations.

## GMTQC for standard groups

Start in a writable directory outside the source and installation trees.
Use new paths for the catalogue and each check file.

```bash
irssg --gmtqc catalogue --groups 123.1.2.7.L 194.1.6.1.P -j 1
irssg --gmtqc-check catalogue 123.1.2.7.L kv-check.json
irssg --gmtqc-check catalogue 194.1.6.1.P mn-check.json
```

Use `--list groups.txt` instead of `--groups ...` for a whitespace-separated
list. The catalogue computes the double-valued sector for collinear SSGs,
and both single- and double-valued sectors for coplanar and noncoplanar SSGs.
This sector selection applies to the catalogue, not to the band commands.

After a successful exit, check that `catalogue/summary.json` has
`"complete": true`. The two examples give these entries in `metrics.csv`:

| SSG | Sector | d_CR | d_BR | SI group | EBRs | Disconnected EBRs |
| --- | --- | ---: | ---: | --- | ---: | ---: |
| `123.1.2.7.L` | Double | 27 | 27 | 0 | 64 | 0 |
| `194.1.6.1.P` | Double | 13 | 13 | 0 | 28 | 4 |
| `194.1.6.1.P` | Single | 13 | 13 | 0 | 28 | 4 |

Here `0` denotes the trivial **indicator group**. For the EBRs and their
splittings, read `catalogue/physical/<SSG>/physical.json`, not the raw
induction candidates. Distinct inducing sources can share a representation
vector. See the [GMTQC notes](irssg/engine/GMTQC/README.md) for the file schema.

## Material calculations

Historical material tables are not distributed. For older data, the optional
`IRSSG_ATOMIC_BASIS` directory can supply local checksummed atomic basis
tables. New calculations normally generate their own `tqc.data`.

### 1. Prepare the tables

Use the magnetic structure before self-consistency, in the calculation
basis. Run this in a fresh directory containing the magnetic `POSCAR`:

```bash
irssg --tqc -c POSCAR --group-type double --workers 1 --no-web-json --output-dir tables
```

This generates the SSG and MSG operation files in the working directory
and the material tables in `tables/tqc.data`. Use `KPOINTS.ssg` for the
NSOC branch and `KPOINTS.msg` for the SOC branch when provided. Do not
substitute a band path for the required sampling points. Material and
catalogue label numbers need not agree, even for the same group.

For example, the double-valued SSG calculation gives the trivial indicator
group for both example structures. The corresponding MSG indicator groups
are Z₂ × Z₄ for KV₂Se₂O and Z₂ × Z₂ for Mn₃Sn. These are **group results**,
not classifications of the two materials.

### 2. Classify the occupied bands

Provide matching data from a single branch. The simplest layout is:

```text
case/
├── POSCAR
├── OUTCAR
├── EIGENVAL
├── WAVECAR
├── tqc.data
└── ssg.data          # use msg.data instead for SOC
```

Keep the pre-SCF operation order, spin basis and cell used to produce the
tables. The code can also read pointwise wavefunctions and check additional
samples in sibling `scf/` and `band/` directories. Keep unrelated calculations
out of that directory layout.

```bash
irssg --at-filling case diagnosis
```

`diagnosis` must not exist and must be outside `case`. The program reads
existing wavefunctions; it does not start VASP. `NELECT` fixes the occupied
rank, combining the two spin channels for collinear `ISPIN=2` data. An
explicit `--filling N` is an assertion that `N` equals `NELECT`, not a way
to change the electron count.

Energies order the states. A small energy separation alone is not an ESFD
criterion. The program checks whether the occupied subspace is closed under
the little group, including antiunitary operations. An ESFD requires evidence
that the required rank cuts a protected multiplet. If a sum of complete
coirreps can realize the rank but the actual occupied projector cannot be
verified, that point is inconclusive.

Inspect `diagnosis/classification.json`:

| Field | Meaning |
| --- | --- |
| `status` | Final result: `FEM`, `ESFD`, `ESM`, `SITM`, `Fragile`, `Conv./Trivial` or `Unresolved`. |
| `spectral` | Result before applying the separate filling-enforced-metal rule. |
| `requested_filling` | Electron count used in the calculation. |
| `standard_witnesses`, `extra_witnesses` | Numbers of verified filling obstructions on the required and additional samples. |
| `cr`, `SI`, `atomic` | Compatibility, indicators and atomic decomposition, when evaluated. |
| `grid_status`, `sampling_caveat` | Which samples were available and whether coverage was limited. |

A missing result is not a zero indicator. `Unresolved` is not a trivial
classification. Sampled points alone do not rule out crossings elsewhere or
determine whether a protected degeneracy is a point, line or surface.

For NSOC, `irssg --gmtqc-material case crosscheck` also compares the
material's CR and BR ranks and abstract SI group with the standard calculation.
Read `crosscheck/report.json`. This comparison does not identify individual
coirrep labels or SI generators across bases.

## Citation

S. Zhang, Z. Song, Z. Fang, H. Weng and Z. Wang,
[IRSSG: An open-source software package for spin space groups](https://doi.org/10.1016/j.cpc.2026.110190),
*Computer Physics Communications* **326**, 110190 (2026).

For the GMTQC framework, see [arXiv:2612.37788](https://arxiv.org/abs/2612.37788).

## License

[GNU General Public License v3.0](LICENSE).
