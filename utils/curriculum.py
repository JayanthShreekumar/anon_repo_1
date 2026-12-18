"""Curriculum scheduling for the direct-noise state-space ICM-VAE."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class CurriculumPhase:
    """Effective training settings for one epoch of the staged curriculum."""

    name: str
    index: int
    epoch_in_phase: int
    phase_epochs: int
    train_encoder: bool
    train_affine_scm_flow: bool
    train_temporal_prior: bool
    train_masked_target_transitions_only: bool
    train_decoder: bool
    reconstruction_weight: float
    z_kl_beta: float
    epsilon_kl_beta: float
    masked_reconstruction_weight: float
    masked_first_difference_weight: float
    masked_target_z_kl_weight: float
    sample_epsilon: bool


CURRICULUM_PHASE_FIELDS = (
    ("reconstruction_pretrain", "curriculum_reconstruction_pretrain_epochs"),
    ("dynamic_prior_warmup", "curriculum_dynamic_prior_warmup_epochs"),
    ("epsilon_kl_warmup", "curriculum_epsilon_kl_warmup_epochs"),
    ("full_vae", "curriculum_full_vae_epochs"),
    ("masked_target_finetune", "curriculum_masked_target_finetune_epochs"),
)


def linear_warmup_fraction(epoch: int, warmup_epochs: int) -> float:
    """Return a zero-to-one ramp that reaches one on the final warmup epoch."""

    if warmup_epochs < 0:
        raise ValueError("warmup_epochs must be >= 0")
    if warmup_epochs == 0 or epoch > warmup_epochs:
        return 1.0
    if warmup_epochs == 1:
        return 1.0
    return float(epoch - 1) / float(warmup_epochs - 1)


def curriculum_phase_for_epoch(config: Any, epoch: int) -> CurriculumPhase:
    """Return the active curriculum phase and effective loss weights."""

    if epoch < 1 or epoch > config.total_epochs:
        raise ValueError(
            f"epoch must be in [1, {config.total_epochs}], got {epoch}"
        )

    start_epoch = 1
    for phase_index, (name, field_name) in enumerate(CURRICULUM_PHASE_FIELDS):
        phase_epochs = int(getattr(config, field_name))
        if phase_epochs == 0:
            continue
        end_epoch = start_epoch + phase_epochs - 1
        if start_epoch <= epoch <= end_epoch:
            epoch_in_phase = epoch - start_epoch + 1
            return build_curriculum_phase(
                config=config,
                name=name,
                index=phase_index,
                epoch_in_phase=epoch_in_phase,
                phase_epochs=phase_epochs,
            )
        start_epoch = end_epoch + 1

    raise RuntimeError("No curriculum phase found; config.total_epochs is inconsistent")


def build_curriculum_phase(
    *,
    config: Any,
    name: str,
    index: int,
    epoch_in_phase: int,
    phase_epochs: int,
) -> CurriculumPhase:
    """Create one phase object with the intended staged-training behavior."""

    if name == "reconstruction_pretrain":
        return CurriculumPhase(
            name=name,
            index=index,
            epoch_in_phase=epoch_in_phase,
            phase_epochs=phase_epochs,
            train_encoder=True,
            train_affine_scm_flow=True,
            train_temporal_prior=False,
            train_masked_target_transitions_only=False,
            train_decoder=True,
            reconstruction_weight=config.reconstruction_weight,
            z_kl_beta=0.0,
            epsilon_kl_beta=0.0,
            masked_reconstruction_weight=0.0,
            masked_first_difference_weight=0.0,
            masked_target_z_kl_weight=0.0,
            sample_epsilon=False,
        )
    if name == "dynamic_prior_warmup":
        z_warmup_fraction = linear_warmup_fraction(
            epoch_in_phase,
            phase_epochs,
        )
        return CurriculumPhase(
            name=name,
            index=index,
            epoch_in_phase=epoch_in_phase,
            phase_epochs=phase_epochs,
            train_encoder=False,
            train_affine_scm_flow=True,
            train_temporal_prior=True,
            train_masked_target_transitions_only=False,
            train_decoder=False,
            # The flow is now inside the decoder path. Reconstruction remains
            # active so KL-only flow updates cannot destroy the frozen
            # encoder/decoder interface; only flow/prior parameters can update.
            reconstruction_weight=config.reconstruction_weight,
            z_kl_beta=config.z_kl_weight * z_warmup_fraction,
            epsilon_kl_beta=0.0,
            masked_reconstruction_weight=0.0,
            masked_first_difference_weight=0.0,
            masked_target_z_kl_weight=0.0,
            sample_epsilon=False,
        )
    if name == "epsilon_kl_warmup":
        epsilon_warmup_fraction = linear_warmup_fraction(
            epoch_in_phase,
            phase_epochs,
        )
        # If dynamic-prior warmup was skipped, introduce the z KL gradually here
        # as well. Otherwise it stays at the full value reached in that phase.
        z_kl_beta = config.z_kl_weight
        if config.curriculum_dynamic_prior_warmup_epochs == 0:
            z_kl_beta *= epsilon_warmup_fraction
        return CurriculumPhase(
            name=name,
            index=index,
            epoch_in_phase=epoch_in_phase,
            phase_epochs=phase_epochs,
            train_encoder=True,
            train_affine_scm_flow=True,
            train_temporal_prior=True,
            train_masked_target_transitions_only=False,
            train_decoder=True,
            reconstruction_weight=config.reconstruction_weight,
            z_kl_beta=z_kl_beta,
            epsilon_kl_beta=(
                config.epsilon_kl_weight * epsilon_warmup_fraction
            ),
            masked_reconstruction_weight=0.0,
            masked_first_difference_weight=0.0,
            masked_target_z_kl_weight=0.0,
            sample_epsilon=True,
        )
    if name == "full_vae":
        return CurriculumPhase(
            name=name,
            index=index,
            epoch_in_phase=epoch_in_phase,
            phase_epochs=phase_epochs,
            train_encoder=True,
            train_affine_scm_flow=True,
            train_temporal_prior=True,
            train_masked_target_transitions_only=False,
            train_decoder=True,
            reconstruction_weight=config.reconstruction_weight,
            z_kl_beta=config.z_kl_weight,
            epsilon_kl_beta=config.epsilon_kl_weight,
            masked_reconstruction_weight=0.0,
            masked_first_difference_weight=0.0,
            masked_target_z_kl_weight=0.0,
            sample_epsilon=True,
        )
    if name == "masked_target_finetune":
        masked_warmup_fraction = linear_warmup_fraction(
            epoch_in_phase,
            config.curriculum_masked_target_warmup_epochs,
        )
        # The first four phases have already established q(epsilon), the affine
        # latent coordinates, the decoder, and the dynamic z prior. This final
        # phase changes only the context-to-target transition used at deployment.
        return CurriculumPhase(
            name=name,
            index=index,
            epoch_in_phase=epoch_in_phase,
            phase_epochs=phase_epochs,
            train_encoder=False,
            train_affine_scm_flow=False,
            train_temporal_prior=True,
            train_masked_target_transitions_only=True,
            train_decoder=False,
            reconstruction_weight=0.0,
            z_kl_beta=0.0,
            epsilon_kl_beta=0.0,
            masked_reconstruction_weight=(
                config.masked_reconstruction_weight * masked_warmup_fraction
            ),
            masked_first_difference_weight=(
                config.masked_first_difference_weight * masked_warmup_fraction
            ),
            # Unlike the masked reconstruction term, this anchor is active for
            # the whole phase so the target prior cannot drift while the
            # physical loss is warming up.
            masked_target_z_kl_weight=config.masked_target_z_kl_weight,
            sample_epsilon=False,
        )
    raise ValueError(f"Unknown curriculum phase {name!r}")


def final_curriculum_phase_name(config: Any) -> str:
    """Return the last non-empty phase; best checkpoints are compared there only."""

    final_name = ""
    for name, field_name in CURRICULUM_PHASE_FIELDS:
        if int(getattr(config, field_name)) > 0:
            final_name = name
    if not final_name:
        raise ValueError("At least one curriculum phase must have epochs > 0")
    return final_name


def checkpoint_metrics_are_comparable(
    config: Any,
    phase: CurriculumPhase,
) -> bool:
    """Return whether this epoch uses the stable final-phase objective.

    Validation losses from a warmup are not directly comparable because their
    coefficients differ. In particular, a zero-weight masked epoch will almost
    always have a lower total loss than a later full-weight masked epoch even
    when the later model is better. Checkpoint selection therefore starts only
    after every coefficient that changes in the final phase has reached its
    configured value.
    """

    if phase.name != final_curriculum_phase_name(config):
        return False
    if phase.name in {"dynamic_prior_warmup", "epsilon_kl_warmup"}:
        # These phases spend their entire duration warming a KL coefficient, so
        # only their final epoch has the complete phase objective.
        return phase.epoch_in_phase == phase.phase_epochs
    if phase.name == "masked_target_finetune":
        first_full_weight_epoch = max(
            1,
            int(config.curriculum_masked_target_warmup_epochs),
        )
        return phase.epoch_in_phase >= first_full_weight_epoch
    return True
