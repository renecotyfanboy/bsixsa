r"""Neural posterior estimators and the proposals they give at the observation.

A neural posterior estimator (NPE) is a normalising flow trained to
approximate $p(u \mid z)$, the posterior of the cube parameters $u$ given the
code $z$ of a spectrum. Evaluated at the observed code, it becomes a
[`Proposal`][bsixsa.backend.sixsa.certify.Proposal].
"""

from __future__ import annotations

import copy
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.special import logsumexp

from ..._torch_utils import torch_threads
from .certify import Proposal

__all__ = ["FlowProposal", "MixtureProposal", "train_flow"]

# Training settings of every flow; the configurable ones are in `FlowConfig`.
_LEARNING_RATE = 1e-3
_VALIDATION_FRACTION = 0.2
_CLIP_MAX_NORM = 1.0
# A training whose loss turns NaN or infinite is retried this many times,
# each time with half the learning rate and another seed.
_DIVERGENCE_RETRIES = 2
# Whole words only: "inference" or "maintenance" in an unrelated error must not trigger a retry.
_DIVERGENCE_WORDS = re.compile(r"\b(nan|inf|infinite|infinity)\b")


class FlowProposal:
    """A trained conditional estimator evaluated at the observation's code."""

    def __init__(self, estimator: Any, z_obs: np.ndarray, *, name: str, batch: int = 50_000) -> None:
        self.estimator = estimator
        self.z_obs = np.array(z_obs, dtype=np.float64, copy=True).reshape(-1)
        self.name = str(name)
        self.batch = int(batch)
        self._condition = torch.as_tensor(self.z_obs, dtype=torch.float32).reshape(1, -1)
        self.d = int(np.prod(tuple(estimator.input_shape)))

    def sample_raw(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Draw ``(n, d)`` points, seeded from *rng*."""
        n = int(n)
        # sbi samples with torch's global generator.
        torch.manual_seed(int(rng.integers(2**31 - 1)))
        parts = []
        with torch.no_grad():
            for start in range(0, n, self.batch):
                m = min(self.batch, n - start)
                draws = self.estimator.sample((m,), condition=self._condition)
                parts.append(draws.reshape(m, -1).to(torch.float64).numpy())
        return np.concatenate(parts, axis=0) if parts else np.empty((0, self.d), dtype=np.float64)

    def log_prob_raw(self, u: np.ndarray) -> np.ndarray:
        """Log density at *u*; ``-inf`` on rows with non-finite entries."""
        with np.errstate(over="ignore", invalid="ignore"):
            points = np.asarray(u, dtype=np.float64).reshape(-1, self.d).astype(np.float32)
        out = np.full(points.shape[0], -np.inf, dtype=np.float64)
        rows = np.flatnonzero(np.isfinite(points).all(axis=1))
        with torch.no_grad():
            for start in range(0, rows.size, self.batch):
                idx = rows[start : start + self.batch]
                # sbi expects inputs shaped (sample, batch, d).
                inputs = torch.from_numpy(points[idx]).reshape(-1, 1, self.d)
                log_q = self.estimator.log_prob(inputs, condition=self._condition)
                out[idx] = log_q.reshape(-1).to(torch.float64).numpy()
        return out


class MixtureProposal:
    """Equal-weight mixture of proposals."""

    def __init__(self, members: Sequence[Proposal], name: str = "mixture") -> None:
        self.members = list(members)
        self.name = str(name)
        self.d = int(self.members[0].d)

    def sample_raw(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Draw *n* points, a multinomial share from each member."""
        n = int(n)
        counts = rng.multinomial(n, np.full(len(self.members), 1.0 / len(self.members)))
        parts = [m.sample_raw(int(c), rng) for m, c in zip(self.members, counts) if c > 0]
        u = np.concatenate(parts, axis=0) if parts else np.empty((0, self.d), dtype=np.float64)
        # Shuffled so that any prefix of the draws is itself a sample of the mixture.
        return u[rng.permutation(n)]

    def log_prob_raw(self, u: np.ndarray) -> np.ndarray:
        r"""Mixture log density, $\operatorname{logsumexp}_k \log q_k(u) - \log K$."""
        points = np.asarray(u, dtype=np.float64).reshape(-1, self.d)
        log_q = np.stack([np.asarray(m.log_prob_raw(points), dtype=np.float64).reshape(-1) for m in self.members])
        return logsumexp(log_q, axis=0) - np.log(len(self.members))


def _diverged(error: Exception) -> bool:
    """Whether a training error comes from a NaN or infinite loss or parameter."""
    return isinstance(error, (ValueError, RuntimeError)) and bool(_DIVERGENCE_WORDS.search(str(error).lower()))


def train_flow(
    u: np.ndarray,
    z: np.ndarray,
    *,
    model: str,
    hidden_features: int,
    num_transforms: int,
    num_bins: int,
    training_batch_size: int,
    max_num_epochs: int,
    stop_after_epochs: int,
    seed: int,
    log_dir: str | Path,
    threads: int | None = None,
    init: Any | None = None,
) -> tuple[Any, dict]:
    """Train one flow on ``(u, z)`` pairs; return the estimator and its training record.

    *model* is ``"zuko_nsf"`` or ``"zuko_maf"``; *num_bins* applies to
    ``"zuko_nsf"`` only. A training whose loss diverges is retried up to
    twice, each time with half the learning rate and a new seed derived
    from *seed*. Training curves are written to *log_dir* for TensorBoard.
    *threads* sets torch's intra-op threads while it trains (``None`` keeps
    the current setting). With *init*, a trained estimator of the same
    architecture, training starts from a copy of it, z-scoring included,
    instead of a fresh network.
    """
    learning_rate = _LEARNING_RATE
    for attempt in range(_DIVERGENCE_RETRIES + 1):
        attempt_seed = int(seed) if attempt == 0 else int(np.random.default_rng([int(seed), attempt]).integers(2**31 - 1))
        attempt_dir = Path(log_dir) if attempt == 0 else Path(log_dir) / f"retry_{attempt}"
        try:
            with torch_threads(threads):
                estimator, inference = _train_once(
                    u, z, model=model, hidden_features=hidden_features, num_transforms=num_transforms,
                    num_bins=num_bins, training_batch_size=training_batch_size, max_num_epochs=max_num_epochs,
                    stop_after_epochs=stop_after_epochs, learning_rate=learning_rate, seed=attempt_seed,
                    log_dir=attempt_dir, init=init,
                )
            break
        except (ValueError, RuntimeError) as error:
            if not _diverged(error) or attempt == _DIVERGENCE_RETRIES:
                raise
            learning_rate *= 0.5
    summary = inference.summary
    info = {
        "model": str(model),
        "hidden_features": int(hidden_features),
        "num_transforms": int(num_transforms),
        "num_bins": int(num_bins) if model == "zuko_nsf" else None,
        "seed": int(seed),
        "attempts": attempt + 1,
        "learning_rate": learning_rate,
        "log_dir": str(log_dir),
        "epochs_trained": int(summary["epochs_trained"][-1]),
        "best_validation_loss": float(summary["best_validation_loss"][-1]),
    }
    return estimator.eval(), info


def _train_once(
    u: np.ndarray,
    z: np.ndarray,
    *,
    model: str,
    hidden_features: int,
    num_transforms: int,
    num_bins: int,
    training_batch_size: int,
    max_num_epochs: int,
    stop_after_epochs: int,
    learning_rate: float,
    seed: int,
    log_dir: Path,
    init: Any | None = None,
) -> tuple[Any, Any]:
    """One sbi training run; returns the estimator and the sbi inference object (for its summary)."""
    from sbi.inference import NPE_C
    from sbi.inference.trainers.base import TensorBoardTracker
    from sbi.neural_nets import posterior_nn
    from sbi.utils import BoxUniform
    from torch.utils.tensorboard import SummaryWriter

    if model not in ("zuko_nsf", "zuko_maf"):
        raise ValueError(f"model must be 'zuko_nsf' or 'zuko_maf', got {model!r}.")
    # Copies: joblib hands large arrays to its workers as read-only memmaps, which torch would share.
    theta = torch.as_tensor(np.array(u, dtype=np.float32))
    x = torch.as_tensor(np.array(z, dtype=np.float32)).reshape(theta.shape[0], -1)
    d = theta.shape[1]

    torch.manual_seed(int(seed))
    writer = SummaryWriter(log_dir=str(log_dir))
    try:
        if init is None:
            # sbi's own num_bins default (10) differs from zuko's (8): always pass it to a spline flow.
            architecture = {"num_bins": int(num_bins)} if model == "zuko_nsf" else {}
            estimator_builder = posterior_nn(model, hidden_features=hidden_features, num_transforms=num_transforms,
                                             **architecture)
        else:
            def estimator_builder(theta: torch.Tensor, x: torch.Tensor) -> Any:
                """sbi builds the network here: a copy of *init*, so that the previous flow is left as it was."""
                return copy.deepcopy(init)
        inference = NPE_C(
            prior=BoxUniform(torch.zeros(d), torch.ones(d)), density_estimator=estimator_builder,
            show_progress_bars=False, tracker=TensorBoardTracker(writer),
        )
        # Training draws are flat on their region, so the plain maximum-likelihood loss applies.
        estimator = inference.append_simulations(theta, x).train(
            force_first_round_loss=True, training_batch_size=training_batch_size, max_num_epochs=max_num_epochs,
            stop_after_epochs=stop_after_epochs, learning_rate=learning_rate,
            validation_fraction=_VALIDATION_FRACTION, clip_max_norm=_CLIP_MAX_NORM,
        )
    finally:
        writer.close()
    return estimator, inference
