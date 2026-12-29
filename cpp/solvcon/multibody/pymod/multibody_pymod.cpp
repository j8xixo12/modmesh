/*
 * Copyright (c) 2026, solvcon team <contact@solvcon.net>
 * BSD 3-Clause License, see COPYING
 */

#include <solvcon/multibody/pymod/multibody_pymod.hpp> // Must be the first include.

namespace solvcon
{

namespace python
{

struct multibody_pymod_tag
{
}; /* end struct multibody_pymod_tag */

template <>
OneTimeInitializer<multibody_pymod_tag> & OneTimeInitializer<multibody_pymod_tag>::me()
{
    static OneTimeInitializer<multibody_pymod_tag> instance;
    return instance;
}

void initialize_multibody(pybind11::module & mod)
{
    auto initialize_impl = [](pybind11::module & mod)
    {
        wrap_multibody(mod);
        auto track = mod.def_submodule("track", "Dry asphalt vehicle experiment");
        wrap_track(track);
    };

    OneTimeInitializer<multibody_pymod_tag>::me()(mod, initialize_impl);
}

} /* end namespace python */

} /* end namespace solvcon */

// vim: set ff=unix fenc=utf8 et sw=4 ts=4 sts=4:
