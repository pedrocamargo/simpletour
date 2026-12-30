project(
    'simpletour',
    'cpp',
    'cython',
    default_options: ['cpp_std=c++17', 'cython_language=cpp', 'buildtype=release', 'b_ndebug=if-release'],
    version: '0.7.0',
    meson_version: '>=1.1',  # for meson.options
    license: 'AGPL-3.0-or-later OR LicenseRef-simpletour-commercial',
    license_files: ['LICENSE', 'LICENSE-COMMERCIAL.md', 'COPYING'],
)

add_project_arguments('-X', 'embedsignature=True', language: 'cython')

py = import('python').find_installation(pure: false)

openmp = dependency('openmp')

baseline = get_option('x86_64_baseline')
if host_machine.cpu_family() == 'x86_64' and baseline != 'none'
    if meson.get_compiler('cpp').get_argument_syntax() != 'msvc'
        add_project_arguments('-march=x86-64-' + baseline, language: 'cpp')
    elif baseline == 'v3'
        add_project_arguments('/arch:AVX2', language: 'cpp')
    endif
endif

subdir('src/simpletour')
