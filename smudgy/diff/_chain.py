"""Chain rule through the smoothing computed from the particles."""

from collections.abc import Callable
from dataclasses import dataclass

from ..ghosts import add_from_ghosts
from ._common import _SMOOTHING


@dataclass(frozen=True)
class SmoothingChain:
    """Adjoint of the last smoothing computation of a point cloud.

    Parameters
    ----------
    inputs : tuple of str
        What the smoothing depends on.
    pullback : callable
        Maps the gradient with respect to the smoothing to a dict with one
        gradient per entry of `inputs`. A collective call.
    """

    inputs: tuple
    pullback: Callable

    def needed(self, wrt):
        """Whether any input in `wrt` acts through the smoothing."""
        return bool({*self.inputs} & {*wrt})

    def add(self, grads, grad_smoothing):
        """Add the part through the smoothing to the gradients in `grads`."""
        for name, grad in self.pullback(grad_smoothing).items():
            if name in grads:
                grads[name] = grads[name] + grad


def smoothing_chain(pc, structure):
    """Return the :class:`SmoothingChain` of `structure`.

    None if the smoothing does not depend on the particles: values assigned by
    ``set_smoothing``, or no smoothing at all.
    """
    from ..backend.quadrants.smoothing_adjoint import hmat_vjp, hsml_vjp

    name = _SMOOTHING[structure]
    origin = pc.smoothing.origin.get(name)
    if name is None or origin is None:
        return None
    covariant = structure == "covariant"
    names = (name, f"{name}_eigvals", f"{name}_eigvecs") if covariant else (name,)
    if any(getattr(pc.smoothing, k) is not a for k, a in zip(names, origin.results)):
        return None  # replaced since

    comm, ghosts, boxsize = pc.comm, origin.ghosts, pc.boxsize
    queries, nn_inds = pc.decomposition.local_positions, ghosts.nn_inds
    # local particles followed by ghosts
    positions, weights = pc._combined_positions_weights(
        ghosts.ghost_positions, ghosts.ghost_weights
    )
    if not covariant:

        def pullback(cotangent):
            grad_queries, grad_positions = hsml_vjp(
                cotangent, queries, positions, nn_inds, boxsize
            )
            grad_positions = add_from_ghosts(comm, ghosts, grad_positions)
            return {"positions": grad_queries + grad_positions}

        return SmoothingChain(("positions",), pullback)

    options = dict(origin.tensor_options)
    if options["volume_preserving"]:
        options["hsml"] = ghosts.nn_dists[:, -1]

    def pullback(cotangent):
        grad_queries, grad_positions, grad_weights = hmat_vjp(
            cotangent, queries, positions, weights, nn_inds, boxsize, **options
        )
        grad_positions = add_from_ghosts(comm, ghosts, grad_positions)
        grad_weights = add_from_ghosts(comm, ghosts, grad_weights)
        return {"positions": grad_queries + grad_positions, "weights": grad_weights}

    return SmoothingChain(("positions", "weights"), pullback)
