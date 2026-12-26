project('irssg', 'fortran', 'c',
  version : '1.1.0rc1',
  meson_version : '>=1.3',
  default_options : ['buildtype=release']
)

py = import('python').find_installation(pure: false)
site = py.get_install_dir()
pkg = site / 'irssg'
ssg = pkg / 'ssg'
fc = meson.get_compiler('fortran')
# Keep the cluster build's source order and preprocessor flags.
plan = files('native.json')
sources = run_command(py, '-c',
  'import json, sys; print(*json.load(open(sys.argv[1]))["sources"], sep=chr(10))', plan,
  check: true).stdout().strip().split('\n')
flags = run_command(py, '-c',
  'import json, sys; print(*json.load(open(sys.argv[1]))["flags"])', plan,
  check: true).stdout().strip().split()
if host_machine.system() == 'darwin'
  linalg = [dependency('appleframeworks', modules: 'Accelerate')]
else
  linalg = [fc.find_library('lapack'), fc.find_library('blas')]
endif
executable('irssg', sources,
  fortran_args: flags, dependencies: linalg, pie: true,
  install: true, install_dir: pkg / 'bin')
shared_library('intlng', 'src_mom2ssg/smith_form/libintlng.c',
  name_suffix: 'so', install: true, install_dir: ssg / 'smith_form')
install_subdir('irssg', install_dir: site,
  exclude_directories: ['__pycache__', 'engine/__pycache__', 'nominal/__pycache__', 'data/atomic_basis'])
install_subdir('tqc', install_dir: site, exclude_directories: ['__pycache__'])
install_subdir('src_mom2ssg', install_dir: ssg, strip_directory: true,
  exclude_directories: ['__pycache__', 'smith_form/__pycache__'],
  exclude_files: ['ssg_data/identify.pkl.tar.gz', 'ssg_data/identify.pkl', 'smith_form/libintlng.so'])
install_subdir('lib/kLittleGroups', install_dir: pkg / 'data')

# Both readers use the same verified database. Never extract into the checkout.
database = configure_file(
  input: 'src_mom2ssg/ssg_data/identify.pkl.tar.gz',
  output: 'identify.pkl',
  command: [py, files('build_support/unpack_database.py'), '@INPUT@', '@OUTPUT@'])
install_data(database, install_dir: pkg / 'engine' / 'GMTQC' / 'src')
