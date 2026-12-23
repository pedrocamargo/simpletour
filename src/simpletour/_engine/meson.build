engine_modules = ['_rng', '_choice', '_destination', '_detour', '_departure_mode', '_skims']

foreach module : engine_modules
    py.extension_module(
        module,
        module + '.pyx',
        dependencies: [openmp],
        include_directories: include_directories('.'),
        install: true,
        subdir: 'simpletour/_engine',
    )
endforeach

py.install_sources(['__init__.py'], subdir: 'simpletour/_engine')
