"""Tests for the generation perturbation section the interactive interface writes (#112)."""

from copy import deepcopy
from pathlib import Path
from typing import Any

import pytest
import yaml

from gridfm_datakit.config import validate_static_config
from gridfm_datakit.interactive import _generation_perturbation_config


def _default_config() -> dict[str, Any]:
    """Return an independent copy of the default static configuration."""
    with Path("scripts/config/default.yaml").open() as stream:
        return deepcopy(yaml.safe_load(stream))


def test_sigma_is_written_for_cost_perturbation() -> None:
    """cost_perturbation reads sigma, so the interface writes it."""
    assert _generation_perturbation_config("cost_perturbation", 0.3) == {
        "type": "cost_perturbation",
        "sigma": 0.3,
    }


@pytest.mark.parametrize("perturbation_type", ["cost_permutation", "none"])
def test_sigma_is_not_written_for_types_that_ignore_it(perturbation_type: str) -> None:
    """cost_permutation and none ignore sigma, so the interface leaves it out."""
    assert _generation_perturbation_config(perturbation_type, 0.3) == {
        "type": perturbation_type,
    }


@pytest.mark.parametrize(
    "perturbation_type",
    ["cost_permutation", "cost_perturbation", "none"],
)
def test_written_section_is_a_valid_config(perturbation_type: str) -> None:
    """The section the interface writes passes config validation for every type."""
    config = _default_config()
    config["generation_perturbation"] = _generation_perturbation_config(
        perturbation_type,
        1.0,
    )
    validate_static_config(config)


@pytest.mark.parametrize(
    "path",
    sorted(Path("scripts/config").glob("*.yaml")),
    ids=lambda path: path.name,
)
def test_example_configs_set_sigma_only_for_cost_perturbation(path: Path) -> None:
    """The example configs set generation sigma only where it is read."""
    with path.open() as stream:
        section = yaml.safe_load(stream)["generation_perturbation"]
    if section["type"] != "cost_perturbation":
        assert "sigma" not in section
