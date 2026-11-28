"""Compile once, swap data: nutpie sampling that reuses a compiled model.

``pm.sample(nuts_sampler="nutpie")`` recompiles the model on every call (about
20 to 40 s). Rounds and folds of one design differ only in their ``pm.Data``
values, so a worker compiles the first model and later models of the same
structure reuse it through ``CompiledPyMCModel.with_data``.

The draws must be bit-identical to the ``pm.sample`` path, so this module
replays exactly what PyMC 5.28's nutpie branch does: the same ``nutpie.sample``
arguments, the seed ``_get_seeds_per_chain(random_seed, 1)[0]``, the BLAS
limiter ``pm.sample`` wraps around it, and the constant/observed data groups it
adds to the trace. ``tests/unit/test_compiled_sampler.py`` pins the equality.

A compiled model is reused only when it is provably safe: the caller supplies a
key naming everything baked into the graph (design, priors), the model's data
names, shapes, dtypes and coordinate sizes must match, no free variable may
depend on a data array (its initial point is computed from the first model's
values), and there must be no observed variables.
"""

from __future__ import annotations

import dataclasses
import hashlib
import time
from collections import OrderedDict
from collections.abc import Hashable
from typing import TYPE_CHECKING, Any

import numpy as np
import structlog

if TYPE_CHECKING:  # pragma: no cover - for type checking only
    import arviz as az
    import pymc as pm

    from pipeline.reconcilers.model import SamplerSettings

__all__ = ["clear_cache", "sample_compiled", "structure_key"]

logger = structlog.get_logger()

# A worker meets one or two structures (rounds, joint); a few is plenty.
_MAX_CACHED = 4
_CACHE: OrderedDict[Hashable, Any] = OrderedDict()


def clear_cache() -> None:
    """Drop every cached compiled model."""
    _CACHE.clear()


def structure_key(*parts: object) -> str:
    """Digest of everything baked into a model's graph.

    Args:
        *parts: Dataclasses, arrays and plain values. Arrays hash by dtype,
            shape and bytes; dataclasses by their fields; sequences by their
            items; None, bool, int, float, str and bytes by repr.

    Returns:
        A hex digest.

    Raises:
        TypeError: On a part of any other type, or an object-dtype array,
            whose repr could silently collide or vary between processes.
    """
    digest = hashlib.sha256()
    for part in parts:
        _feed(digest, part)
    return digest.hexdigest()


def _feed(digest: Any, value: object) -> None:
    if isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise TypeError("structure_key cannot hash an object-dtype array")
        digest.update(f"nd:{value.dtype.str}:{value.shape}".encode())
        digest.update(np.ascontiguousarray(value).tobytes())
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        digest.update(f"dc:{type(value).__qualname__}".encode())
        for field in dataclasses.fields(value):
            digest.update(field.name.encode())
            _feed(digest, getattr(value, field.name))
    elif isinstance(value, list | tuple):
        digest.update(f"seq:{len(value)}".encode())
        for item in value:
            _feed(digest, item)
    elif value is None or isinstance(value, bool | int | float | str | bytes | np.generic):
        # The type name keeps 1, 1.0, True and "1" apart.
        digest.update(f"{type(value).__name__}:{value!r}".encode())
    else:
        raise TypeError(f"structure_key cannot hash {type(value).__qualname__}")


def _reusable(model: pm.Model) -> bool:
    """Whether data swapping is safe for this model's graph."""
    from pytensor.graph.traversal import ancestors  # noqa: PLC0415 - deferred, see pymc

    if model.observed_RVs:
        return False
    data = set(model.data_vars)
    return not data.intersection(ancestors(model.free_RVs))


def _signature(model: pm.Model, key: Hashable) -> Hashable:
    data = tuple(
        sorted(
            (v.name, tuple(v.get_value().shape), v.get_value().dtype.str) for v in model.data_vars
        )
    )
    coords = tuple(sorted((str(k), len(v)) for k, v in model.coords.items()))
    return (key, data, coords)


def _shared_names(compiled: Any) -> set[str]:
    """Names of the shared variables a compiled nutpie model knows.

    nutpie 0.16.11 maps variables to keys in ``shared_var_keys``; 0.16.8 (the
    CI lock) has no such attribute and keys ``shared_data`` by variable name.
    """
    var_keys = getattr(compiled, "shared_var_keys", None)
    if var_keys is not None:
        return {var.name for var in var_keys}
    return set(compiled.shared_data)


def _compiled_for(model: pm.Model, key: Hashable) -> Any:
    """The compiled model for ``model``, from the cache when safe."""
    import nutpie  # noqa: PLC0415 - deferred, see module docstring of reconcilers.model

    if not _reusable(model):
        return nutpie.compile_pymc_model(model, var_names=None)
    signature = _signature(model, key)
    cached = _CACHE.get(signature)
    if cached is None:
        cached = nutpie.compile_pymc_model(model, var_names=None)
        _CACHE[signature] = cached
        while len(_CACHE) > _MAX_CACHED:
            _CACHE.popitem(last=False)
        return cached
    known = _shared_names(cached)
    unknown = sorted(v.name for v in model.data_vars if v.name not in known)
    if unknown:
        # A data var the compiled model never saw would be silently ignored by
        # with_data, so the draws would use stale values: recompile instead.
        for name in unknown:
            logger.warning("compiled_sampler_unknown_data_var", name=name)
        fresh = nutpie.compile_pymc_model(model, var_names=None)
        _CACHE[signature] = fresh
        _CACHE.move_to_end(signature)
        return fresh
    _CACHE.move_to_end(signature)
    return cached.with_data(**{v.name: v.get_value() for v in model.data_vars})


def sample_compiled(
    model: pm.Model, settings: SamplerSettings, kwargs: dict[str, Any], key: Hashable
) -> az.InferenceData:
    """Sample with nutpie as ``pm.sample`` would, reusing a compiled model.

    Args:
        model: The built model.
        settings: Sampler settings (nutpie only).
        kwargs: The ``pm.sample`` kwargs from ``build_sample_kwargs``.
        key: Names everything baked into the graph other than ``pm.Data``
            values; see :func:`structure_key`.

    Returns:
        The posterior, with the groups ``pm.sample`` adds on the nutpie path.
    """
    import nutpie  # noqa: PLC0415
    import pymc as pm_module  # noqa: PLC0415
    from arviz import dict_to_dataset  # noqa: PLC0415
    from arviz.data.base import make_attrs  # noqa: PLC0415
    from pymc.backends.arviz import (  # noqa: PLC0415
        coords_and_dims_for_inferencedata,
        find_constants,
        find_observations,
    )
    from pymc.sampling.mcmc import setup_cores_blas_cores  # noqa: PLC0415
    from pymc.sampling.parallel import _initialize_multiprocessing_context  # noqa: PLC0415
    from pymc.util import _get_seeds_per_chain  # noqa: PLC0415

    nuts_kwargs = dict(kwargs.get("nuts_sampler_kwargs") or {})
    compile_kwargs = {
        k: nuts_kwargs.pop(k) for k in ("backend", "gradient_backend") if k in nuts_kwargs
    }
    if compile_kwargs:
        # Rare; the cache key does not name them, so take the plain path.
        compiled = nutpie.compile_pymc_model(model, var_names=None, **compile_kwargs)
    else:
        compiled = _compiled_for(model, key)

    # pm.sample runs nutpie inside this BLAS limiter; same context, same numerics.
    mp_ctx = _initialize_multiprocessing_context(None, quiet=False)
    limiter, _, _ = setup_cores_blas_cores("auto", settings.chains, settings.cores, mp_ctx)
    t_start = time.time()
    with limiter():
        idata = nutpie.sample(
            compiled,
            draws=settings.draws,
            tune=settings.tune,
            chains=settings.chains,
            target_accept=settings.target_accept,
            seed=_get_seeds_per_chain(settings.random_seed, 1)[0],
            progress_bar=False,
            **nuts_kwargs,
        )
    t_sample = time.time() - t_start
    coords, dims = coords_and_dims_for_inferencedata(model)
    constant_data = dict_to_dataset(
        find_constants(model), library=pm_module, coords=coords, dims=dims, default_dims=[]
    )
    observed_data = dict_to_dataset(
        find_observations(model), library=pm_module, coords=coords, dims=dims, default_dims=[]
    )
    attrs = make_attrs({"sampling_time": t_sample, "tuning_steps": settings.tune}, library=nutpie)
    for name, value in attrs.items():
        idata.posterior.attrs[name] = value
    idata.add_groups(
        {"constant_data": constant_data, "observed_data": observed_data},
        coords=coords,
        dims=dims,
    )
    return idata
