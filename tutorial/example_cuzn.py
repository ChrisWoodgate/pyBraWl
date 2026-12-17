"""Specific heat of equiatomic CuZn at 1000 K, using pybrawl as a library.

Run from the tutorial folder with `python example_cuzn.py`.
"""

import numpy as np

from pybrawl import alloy, analysis, callers, hamiltonian, lattice, model, units

# CuZn on a 4 x 4 x 4 bcc supercell (128 atoms), random atoms swapping places.
spec = alloy.load_alloy(path="alloys/example_cuzn.toml")
shells = lattice.shell_neighbours_3d(
    lengths=(4, 4, 4), n_shells=spec.n_shells, name=spec.lattice
)
mdl = model.Model(
    kind="swap", move=model.any_pair, V=spec.pair_matrices(), shell_table=shells
)
rng = np.random.default_rng(0)
species = spec.initial_species(n_sites=mdl.n_sites, rng=rng)


def total_energy(species):
    return hamiltonian.total_energy(
        species=species, neighbours=mdl.neighbours, shell_of_column=mdl.shell_of_column, V=mdl.V
    )


# Anneal from 3000 K to 100 K to find the energy range.
betas = [units.beta_from_kelvin(T_kelvin=T) for T in np.geomspace(3000, 100, 20)]
anneal = callers.annealing(
    species=species, energy=total_energy(species), rng=rng, model=mdl, beta_r=betas,
    n_burn=200, n_samples=200
)
n_bins = 100
e_min = anneal["energy"].min()
bin_width = (anneal["energy"].max() - e_min) / (n_bins - 1)

# Estimate the density of states with 4 parallel walkers.
ln_g, _, _, walkers = callers.wang_landau(
    starts=[(species, total_energy(species))] * 4, rng=rng, model=mdl, e_min=e_min,
    bin_width=bin_width, n_bins=n_bins, log_f_fin=1e-4
)

# Sample with the density of states fixed, then reweight to 1000 K.
species, energy = walkers[0]
samples = callers.wang_landau_sampler(
    species=species, energy=energy, rng=rng, model=mdl, e_min=e_min, bin_width=bin_width,
    n_bins=n_bins, ln_g=ln_g, n_samples=20_000
)
c = analysis.reweighted_specific_heat(
    energy=samples["energy"], ln_g=samples["ln_g"], T=[1000], n_sites=mdl.n_sites
)
print(f"C / (N k_B) at 1000 K: {c[0]:.2f}")
