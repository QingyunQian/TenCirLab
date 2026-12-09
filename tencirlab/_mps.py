"""Fixed-shape representation for compiled site scans on open-boundary MPSs."""

import jax
import jax.numpy as jnp


def pad_mps(tensors: tuple[jax.Array, ...]) -> jax.Array:
    """Stack sites into (sites, bond, physical dimension, bond) with zero padding."""
    bond = max(site.shape[2] for site in tensors)
    return jnp.stack(
        [
            jnp.pad(
                site, ((0, bond - site.shape[0]), (0, 0), (0, bond - site.shape[2]))
            )
            for site in tensors
        ]
    )


def site_tensors(padded: jax.Array) -> tuple[jax.Array, ...]:
    """Expose the open boundary and retain the brickwork's allocated internal bonds."""
    sites = list(padded)
    sites[0] = sites[0][:1]
    sites[-1] = sites[-1][:, :, :1]
    return tuple(sites)
