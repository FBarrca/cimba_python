# Build the Python-independent runtime against the unchanged Cimba submodule.
project(
    'pycimba',
    'c',
    version: '0.13.0',
    meson_version: '>=1.1.0',
    # Fast wheels by default. Use -Dbuildtype=debugoptimized for native INFO logs.
    default_options: ['buildtype=release'],
)

py = import('python').find_installation(pure: false)
cc = meson.get_compiler('c')

# On Linux the engine uses initial-exec TLS. Export only the PyCimba
# ABI so the linker can drop unused engine routines and their thread-local
# buffers. This leaves room for OpenMP runtimes loaded by other packages.
module_defs = files('src/cimba/native/cimba.def')[0]
native_link_args = []
native_link_deps = []
if host_machine.system() == 'linux'
    add_global_arguments('-ffunction-sections', '-fdata-sections', language: 'c')
    names = import('fs').read(module_defs).replace('EXPORTS', '').split()
    native_link_deps += configure_file(
        input: 'src/cimba/native/cimba.map.in',
        output: 'cimba.map',
        configuration: {'SYMBOLS': ';\n        '.join(names)},
    )
    native_link_args += [
        '-Wl,--version-script=' + (meson.current_build_dir() / 'cimba.map'),
        '-Wl,--gc-sections',
    ]
endif

cimba_default_options = [
    'default_library=static',
    'enable_docs=false',
    'warning_level=1',
    'external_context_switch_wrapper=false',
    'enable_extras=false',
]
# Newer Apple clang rejects -ffat-lto-objects while Meson's support probe can
# still claim it works; skip LTO on Darwin until upstream hard-excludes that flag.
if host_machine.system() == 'darwin'
    cimba_default_options += ['lto=disabled']
endif

cimba_proj = subproject('cimba', default_options: cimba_default_options)
cimba_lib = cimba_proj.get_variable('cimba_lib')
# inc_api alone is not enough: upstream's public cmb_process.h includes the
# internal cmi_coroutine.h, which lives in src/ (inc_int).
inc_api = cimba_proj.get_variable('inc_api')
inc_int = cimba_proj.get_variable('inc_int')

m_dep = cc.find_library('m', required: false)
thread_dep = dependency('threads')
native_dependencies = [thread_dep]
if m_dep.found()
    native_dependencies += m_dep
endif

py.install_sources(
    'src/cimba/__init__.py',
    'src/cimba/features.py',
    'src/cimba/sim.py',
    'src/cimba/py.typed',
    subdir: 'cimba',
)

py.install_sources(
    'src/cimba/random/__init__.py',
    'src/cimba/random/__init__.pyi',
    'src/cimba/random/compiled.py',
    subdir: 'cimba/random',
)

py.install_sources(
    'src/cimba/bootstrap/__init__.py',
    subdir: 'cimba/bootstrap',
)

py.install_sources(
    'src/cimba/inputs/__init__.py',
    'src/cimba/inputs/sources.py',
    'src/cimba/inputs/scenarios.py',
    'src/cimba/inputs/predictions.py',
    'src/cimba/inputs/dist.py',
    subdir: 'cimba/inputs',
)

py.install_sources(
    'src/cimba/solvers/__init__.py',
    'src/cimba/solvers/problem.py',
    'src/cimba/solvers/pyomo.py',
    subdir: 'cimba/solvers',
)

py.install_sources('src/cimba/modeling/__init__.py',
                   'src/cimba/modeling/declarations.py', subdir: 'cimba/modeling')
py.install_sources('src/cimba/schema/__init__.py', subdir: 'cimba/schema')
py.install_sources('src/cimba/layout/__init__.py', subdir: 'cimba/layout')
py.install_sources('src/cimba/experiments/__init__.py',
                   'src/cimba/experiments/bindings.py',
                   'src/cimba/experiments/collect.py',
                   'src/cimba/experiments/descriptors.py',
                   'src/cimba/experiments/design.py',
                   'src/cimba/experiments/execution.py',
                   'src/cimba/experiments/inputs.py',
                   'src/cimba/experiments/plan.py',
                   'src/cimba/experiments/retries.py',
                   'src/cimba/experiments/rows.py',
                   'src/cimba/experiments/run.py',
                   'src/cimba/experiments/settings.py',
                   'src/cimba/experiments/snapshot.py',
                   subdir: 'cimba/experiments')
py.install_sources('src/cimba/engine/__init__.py',
                   'src/cimba/engine/abi.py',
                   'src/cimba/engine/highs.py',
                   'src/cimba/engine/library.py',
                   'src/cimba/engine/onnx.py',
                   'src/cimba/engine/random_symbols.py',
                   'src/cimba/engine/runtime.py',
                   'src/cimba/engine/signatures.py',
                   'src/cimba/engine/symbols.py',
                   subdir: 'cimba/engine')
py.install_sources('src/cimba/compiler/__init__.py',
                   'src/cimba/compiler/arrays.py',
                   'src/cimba/compiler/calls.py',
                   'src/cimba/compiler/classes.py',
                   'src/cimba/compiler/closures.py',
                   'src/cimba/compiler/draws.py',
                   'src/cimba/compiler/entries.py',
                   'src/cimba/compiler/enums.py',
                   'src/cimba/compiler/functions.py',
                   'src/cimba/compiler/handles.py',
                   'src/cimba/compiler/inheritance.py',
                   'src/cimba/compiler/inputs.py',
                   'src/cimba/compiler/numba_compat.py',
                   'src/cimba/compiler/observations.py',
                   'src/cimba/compiler/processes.py',
                   'src/cimba/compiler/queues.py',
                   'src/cimba/compiler/resources.py',
                   'src/cimba/compiler/solvers.py',
                   'src/cimba/compiler/spawning.py',
                   'src/cimba/compiler/views.py',
                   subdir: 'cimba/compiler')
py.install_sources('src/cimba/results/__init__.py',
                   'src/cimba/results/intervals.py',
                   'src/cimba/results/samples.py', subdir: 'cimba/results')
py.install_sources('src/cimba/analysis/__init__.py', subdir: 'cimba/analysis')
py.install_sources('src/cimba/optimize/__init__.py',
                   'src/cimba/optimize/constraints.py',
                   'src/cimba/optimize/space.py',
                   'src/cimba/optimize/study.py',
                   'src/cimba/optimize/de.py',
                   'src/cimba/optimize/outcome.py', subdir: 'cimba/optimize')
py.install_sources('src/cimba/diagrams/__init__.py',
                   'src/cimba/diagrams/graph.py',
                   'src/cimba/diagrams/processes.py',
                   subdir: 'cimba/diagrams')

# INFO logging follows the engine's own build: compiled out of release builds.
native_c_args = get_option('buildtype') == 'release' ? ['-DNLOGINFO'] : []
# Match the engine's release build so GCC can also inline across the boundary
# between our runtime and the static engine. The subproject probes LTO support
# and disables it for toolchains where the resulting library cannot be used.
native_options = cimba_proj.get_variable('cimba_lto', [])
if native_options.contains('b_lto=true') and cc.get_id() == 'gcc'
    native_c_args += cc.get_supported_arguments('-fno-semantic-interposition')
endif

# The only native artifact has no Python headers or interpreter linkage.
cimba_native_lib = shared_library(
    'cimba_py',
    'src/cimba/native/capture.c',
    'src/cimba/native/distributions.c',
    'src/cimba/native/entities.c',
    'src/cimba/native/fractional.c',
    'src/cimba/native/highs.c',
    'src/cimba/native/inputs.c',
    'src/cimba/native/onnx.c',
    'src/cimba/native/predictions.c',
    'src/cimba/native/nbshim.c',
    'src/cimba/native/observers.c',
    'src/cimba/native/resource.c',
    'src/cimba/native/retirement.c',
    'src/cimba/native/spawn.c',
    'src/cimba/native/trial.c',
    'src/cimba/native/turn.c',
    'src/cimba/native/verbs.c',
    include_directories: [inc_api, inc_int, 'src/cimba/native'],
    c_args: native_c_args,
    override_options: native_options,
    dependencies: native_dependencies,
    link_whole: cimba_lib,
    link_args: native_link_args,
    link_depends: native_link_deps,
    vs_module_defs: module_defs,
    install: true,
    install_dir: py.get_install_dir() / 'cimba',
)

# Stable target for meson-python's editable rebuilds.
alias_target('cimba_ext', [cimba_native_lib])
