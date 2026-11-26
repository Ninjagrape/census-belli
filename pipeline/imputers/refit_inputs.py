"""What cross-validation needs to redraw substantive rounds for one fold (H2, log 44 18.11).

Per-fold re-imputation refits the outcome model with the held-out fold's
likelihood weight at zero, then redraws rounds from the covariate model's
posterior with acceptance on the training battles. None of that can be rebuilt
by the evaluate stage without re-fitting the covariate model, so the impute
stage writes these inputs beside the rounds. Everything here is outcome-free:
the covariate model has no ``beta_out`` and the x prior moments come from
covariate-only draws.

The file is a pickle (the designs are nested dataclasses of arrays). It is
only ever read after its sha256 matches the one recorded in every round's
manifest, so a swapped or truncated file is refused before it is unpickled.
"""

from __future__ import annotations

import hashlib
import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import numpy as np

from pipeline.imputers.conditional import PosteriorSamples
from pipeline.imputers.design import ImputeDesign
from pipeline.imputers.likelihood import SharedError
from pipeline.modelers.records import ModelDesign

__all__ = [
    "REFIT_INPUTS_NAME",
    "RefitInputs",
    "file_sha256",
    "load_refit_inputs",
    "save_refit_inputs",
]

REFIT_INPUTS_NAME: Final[str] = "refit_inputs.pkl"
SCHEMA_VERSION: Final[int] = 1


@dataclass(frozen=True)
class RefitInputs:
    """The impute stage's outcome-free state, enough to redraw rounds for a fold.

    Attributes:
        impute_design: The impute design (likelihoods, side ids, covariate blocks).
        post: The covariate model's posterior (``beta_out`` absent).
        shared: Reconcile's shared parameter draws, or None.
        model_design: The rounds-independent model design the outcome-model fit used.
        x_mu: Moment-matched prior mean of ``x_A - x_B`` per ``model_design`` battle.
        x_sd: Its prior sd.
        design_hash: ``structural_hash(model_design)``.
        seed: Impute's base seed.
        mnar_delta: The MNAR delta the rounds applied.
        max_tries: Proposal cap per battle per round.
        batch: Proposals per vectorised step.
        schema: File format version.
    """

    impute_design: ImputeDesign
    post: PosteriorSamples
    shared: SharedError | None
    model_design: ModelDesign
    x_mu: np.ndarray
    x_sd: np.ndarray
    design_hash: str
    seed: int
    mnar_delta: float
    max_tries: int
    batch: int
    schema: int = SCHEMA_VERSION


def file_sha256(path: Path) -> str:
    """Hex sha256 of a file.

    Args:
        path: The file.

    Returns:
        The digest.
    """
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_refit_inputs(path: Path, inputs: RefitInputs) -> str:
    """Write the inputs and return the file's sha256 for the manifests.

    Args:
        path: Destination; parents are created.
        inputs: The inputs.

    Returns:
        The sha256 of the written file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(inputs, handle, protocol=pickle.HIGHEST_PROTOCOL)
    return file_sha256(path)


def load_refit_inputs(path: Path, expected_sha256: str) -> RefitInputs:
    """Read the inputs, refusing a missing file, a hash mismatch or a stale schema.

    Args:
        path: The file the manifests name.
        expected_sha256: The hash the manifests record.

    Returns:
        The inputs.

    Raises:
        FileNotFoundError: If the file is missing.
        ValueError: If its hash differs from the manifests' or its schema is not
            this version's.
    """
    if not path.is_file():
        raise FileNotFoundError(
            f"per-fold re-imputation needs {path}, which the impute run's manifests name but "
            "is missing: re-run impute (substantive) to write it"
        )
    actual = file_sha256(path)
    if actual != expected_sha256:
        raise ValueError(
            f"{path.name} does not match its manifest (sha256 {actual[:12]} vs "
            f"{expected_sha256[:12]}): it is from another impute run. Re-run impute."
        )
    # Hash-checked against the manifests above, so this is our own file.
    loaded = pickle.loads(path.read_bytes())  # noqa: S301
    if not isinstance(loaded, RefitInputs) or loaded.schema != SCHEMA_VERSION:
        raise ValueError(f"{path.name} has an unsupported format; re-run impute")
    return loaded
