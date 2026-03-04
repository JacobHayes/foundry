#!/usr/bin/env python3
"""Regression tests for standalone RF3 model.

Tests the full standalone RF3 inference pipeline and compares outputs against
saved baselines, following the same pattern as test_inference_regression.py.

Usage:
    pytest test_standalone_regression.py -v
    pytest test_standalone_regression.py -v --gpu  # GPU tests only

To regenerate baselines:
    python test_standalone_regression.py --save-baselines
"""

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
import torch

# Add paths for imports
REPO_ROOT = Path(__file__).parents[4]  # rf3/
sys.path.insert(0, str(REPO_ROOT / "KernelEvolve" / "models" / "RosettaFold3"))

from model import (
    RF3,
    RF3Config,
    create_test_inputs,
    get_rf3_model_config,
)

from foundry.testing import get_test_data_dir, gpu  # noqa: F401

TEST_DATA_DIR = get_test_data_dir(__file__)
BASELINE_DIR = TEST_DATA_DIR / "standalone_regression_tests"

# Tolerance constants for regression testing
# These account for floating-point precision but are tight enough to catch real regressions
TOLERANCES = {
    "distogram_max": 1e-4,
    "distogram_mean": 1e-5,
    "x_l_max": 1e-3,
    "x_l_mean": 1e-4,
}

# GPU tolerances are looser due to non-determinism in some operations
GPU_TOLERANCES = {
    "distogram_max": 0.5,
    "distogram_mean": 0.1,
    "x_l_max": 2.0,
    "x_l_mean": 0.5,
}


def get_device_and_dtype():
    """Get appropriate device and dtype for testing."""
    if torch.cuda.is_available():
        return torch.device("cuda"), torch.bfloat16
    return torch.device("cpu"), torch.float32


def save_baseline_outputs(outputs: dict, baseline_path: Path, metadata: dict = None):
    """Save model outputs as baseline for regression testing."""
    baseline_path.mkdir(parents=True, exist_ok=True)

    # Save tensors
    torch.save(
        {
            "X_L": outputs["X_L"].cpu(),
            "distogram": outputs["distogram"].cpu(),
        },
        baseline_path / "outputs.pt",
    )

    # Save metadata
    meta = {
        "X_L_shape": list(outputs["X_L"].shape),
        "distogram_shape": list(outputs["distogram"].shape),
        "X_L_mean": outputs["X_L"].float().mean().item(),
        "X_L_std": outputs["X_L"].float().std().item(),
        "distogram_mean": outputs["distogram"].float().mean().item(),
        "distogram_std": outputs["distogram"].float().std().item(),
    }
    if metadata:
        meta.update(metadata)

    with open(baseline_path / "metadata.json", "w") as f:
        json.dump(meta, f, indent=2)


def load_baseline_outputs(baseline_path: Path) -> dict:
    """Load baseline outputs for comparison."""
    outputs = torch.load(baseline_path / "outputs.pt", map_location="cpu", weights_only=True)

    with open(baseline_path / "metadata.json") as f:
        metadata = json.load(f)

    return {"outputs": outputs, "metadata": metadata}


@pytest.fixture(scope="module")
def device_dtype():
    """Get test device and dtype."""
    return get_device_and_dtype()


@pytest.fixture(scope="module")
def standalone_model(device_dtype):
    """Create standalone model with reduced config for testing."""
    device, dtype = device_dtype

    model_kwargs = get_rf3_model_config(reduced=True)
    model = RF3(**model_kwargs).to(device=device, dtype=dtype)
    model.eval()
    return model


@pytest.fixture(scope="module")
def test_inputs(device_dtype):
    """Create reproducible test inputs."""
    device, dtype = device_dtype

    torch.manual_seed(42)
    np.random.seed(42)

    inputs = create_test_inputs(
        n_tokens=30,
        n_atoms=120,
        n_msa=4,
        n_recycles=1,
        diffusion_batch_size=1,
        device=str(device),
        dtype=dtype,
        config=RF3Config(),
    )

    return inputs


class TestStandaloneForwardPass:
    """Test standalone model forward pass."""

    def test_forward_produces_outputs(self, standalone_model, test_inputs, device_dtype):
        """Test that forward pass produces expected output keys."""
        device, dtype = device_dtype

        with torch.no_grad():
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=(dtype == torch.bfloat16)):
                outputs = standalone_model(
                    input=test_inputs["input"],
                    n_cycle=test_inputs["n_cycle"],
                    coord_atom_lvl_to_be_noised=test_inputs.get("coord_atom_lvl_to_be_noised"),
                )

        assert "X_L" in outputs, "Missing X_L in outputs"
        assert "distogram" in outputs, "Missing distogram in outputs"

    def test_output_shapes(self, standalone_model, test_inputs, device_dtype):
        """Test that outputs have expected shapes."""
        device, dtype = device_dtype
        n_atoms = 120
        n_tokens = 30
        n_bins = 64

        with torch.no_grad():
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=(dtype == torch.bfloat16)):
                outputs = standalone_model(
                    input=test_inputs["input"],
                    n_cycle=test_inputs["n_cycle"],
                    coord_atom_lvl_to_be_noised=test_inputs.get("coord_atom_lvl_to_be_noised"),
                )

        # X_L: (diffusion_batch, n_atoms, 3)
        assert outputs["X_L"].shape[-2] == n_atoms, f"X_L has wrong atom dimension"
        assert outputs["X_L"].shape[-1] == 3, f"X_L should have 3 spatial dimensions"

        # distogram: (batch, n_tokens, n_tokens, n_bins)
        assert outputs["distogram"].shape[-3] == n_tokens
        assert outputs["distogram"].shape[-2] == n_tokens
        assert outputs["distogram"].shape[-1] == n_bins

    def test_no_nan_in_outputs(self, standalone_model, test_inputs, device_dtype):
        """Test that outputs contain no NaN values."""
        device, dtype = device_dtype

        with torch.no_grad():
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=(dtype == torch.bfloat16)):
                outputs = standalone_model(
                    input=test_inputs["input"],
                    n_cycle=test_inputs["n_cycle"],
                    coord_atom_lvl_to_be_noised=test_inputs.get("coord_atom_lvl_to_be_noised"),
                )

        assert not torch.isnan(outputs["X_L"]).any(), "X_L contains NaN values"
        assert not torch.isnan(outputs["distogram"]).any(), "distogram contains NaN values"

    def test_no_inf_in_outputs(self, standalone_model, test_inputs, device_dtype):
        """Test that outputs contain no infinite values."""
        device, dtype = device_dtype

        with torch.no_grad():
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=(dtype == torch.bfloat16)):
                outputs = standalone_model(
                    input=test_inputs["input"],
                    n_cycle=test_inputs["n_cycle"],
                    coord_atom_lvl_to_be_noised=test_inputs.get("coord_atom_lvl_to_be_noised"),
                )

        assert not torch.isinf(outputs["X_L"]).any(), "X_L contains infinite values"
        assert not torch.isinf(outputs["distogram"]).any(), "distogram contains infinite values"


class TestStandaloneRegression:
    """Regression tests comparing outputs against saved baselines."""

    @pytest.fixture
    def baseline_name(self):
        """Get baseline name for current test configuration."""
        device, dtype = get_device_and_dtype()
        return f"reduced_model_{device.type}"

    def test_baseline_exists_or_skip(self, baseline_name):
        """Check if baseline exists, skip if not."""
        baseline_path = BASELINE_DIR / baseline_name
        if not baseline_path.exists():
            pytest.skip(
                f"Baseline not found at {baseline_path}. "
                f"Run with --save-baselines to generate."
            )

    @pytest.mark.skipif(
        not (BASELINE_DIR / "reduced_model_cpu").exists()
        and not (BASELINE_DIR / "reduced_model_cuda").exists(),
        reason="No baselines found. Run with --save-baselines to generate.",
    )
    def test_outputs_match_baseline(self, standalone_model, test_inputs, device_dtype, baseline_name):
        """Test that outputs match saved baseline within tolerance."""
        device, dtype = device_dtype
        baseline_path = BASELINE_DIR / baseline_name

        if not baseline_path.exists():
            pytest.skip(f"Baseline not found: {baseline_path}")

        # Run model
        torch.manual_seed(42)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(42)

        with torch.no_grad():
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=(dtype == torch.bfloat16)):
                outputs = standalone_model(
                    input=test_inputs["input"],
                    n_cycle=test_inputs["n_cycle"],
                    coord_atom_lvl_to_be_noised=test_inputs.get("coord_atom_lvl_to_be_noised"),
                )

        # Load baseline
        baseline = load_baseline_outputs(baseline_path)
        baseline_outputs = baseline["outputs"]

        # Select appropriate tolerances
        tolerances = GPU_TOLERANCES if device.type == "cuda" else TOLERANCES

        # Compare distogram
        distogram_diff = (
            outputs["distogram"].float().cpu() - baseline_outputs["distogram"].float()
        ).abs()
        max_distogram_diff = distogram_diff.max().item()
        mean_distogram_diff = distogram_diff.mean().item()

        print(f"\nDistogram: max_diff={max_distogram_diff:.2e}, mean_diff={mean_distogram_diff:.2e}")

        assert max_distogram_diff < tolerances["distogram_max"], \
            f"Distogram max diff {max_distogram_diff:.2e} exceeds tolerance {tolerances['distogram_max']}"
        assert mean_distogram_diff < tolerances["distogram_mean"], \
            f"Distogram mean diff {mean_distogram_diff:.2e} exceeds tolerance {tolerances['distogram_mean']}"

        # Compare X_L
        x_l_diff = (
            outputs["X_L"].float().cpu() - baseline_outputs["X_L"].float()
        ).abs()
        max_x_l_diff = x_l_diff.max().item()
        mean_x_l_diff = x_l_diff.mean().item()

        print(f"X_L: max_diff={max_x_l_diff:.2e}, mean_diff={mean_x_l_diff:.2e}")

        assert max_x_l_diff < tolerances["x_l_max"], \
            f"X_L max diff {max_x_l_diff:.2e} exceeds tolerance {tolerances['x_l_max']}"
        assert mean_x_l_diff < tolerances["x_l_mean"], \
            f"X_L mean diff {mean_x_l_diff:.2e} exceeds tolerance {tolerances['x_l_mean']}"


class TestStandaloneDeterminism:
    """Test determinism of standalone model."""

    def test_same_seed_same_output(self, device_dtype):
        """Test that same seed produces same output."""
        device, dtype = device_dtype

        # Create model
        model_kwargs = get_rf3_model_config(reduced=True)
        model = RF3(**model_kwargs).to(device=device, dtype=dtype)
        model.eval()

        # Run twice with same seed
        outputs_list = []
        for _ in range(2):
            torch.manual_seed(42)
            np.random.seed(42)
            if device.type == "cuda":
                torch.cuda.manual_seed_all(42)

            inputs = create_test_inputs(
                n_tokens=20,
                n_atoms=80,
                n_msa=2,
                n_recycles=1,
                diffusion_batch_size=1,
                device=str(device),
                dtype=dtype,
            )

            with torch.no_grad():
                with torch.autocast(device_type=device.type, dtype=dtype, enabled=(dtype == torch.bfloat16)):
                    outputs = model(
                        input=inputs["input"],
                        n_cycle=inputs["n_cycle"],
                        coord_atom_lvl_to_be_noised=inputs.get("coord_atom_lvl_to_be_noised"),
                    )
            outputs_list.append(outputs)

        # Compare (on CPU, there should be no non-determinism)
        if device.type == "cpu":
            assert torch.allclose(
                outputs_list[0]["distogram"],
                outputs_list[1]["distogram"],
                atol=1e-5,
            ), "Distogram differs between runs with same seed (CPU)"


@pytest.mark.gpu
class TestStandaloneGPU:
    """GPU-specific tests for standalone model."""

    def test_gpu_forward_pass(self):
        """Test forward pass on GPU."""
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")

        device = torch.device("cuda")
        dtype = torch.bfloat16

        model_kwargs = get_rf3_model_config(reduced=True)
        model = RF3(**model_kwargs).to(device=device, dtype=dtype)
        model.eval()

        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)

        inputs = create_test_inputs(
            n_tokens=30,
            n_atoms=120,
            n_msa=4,
            n_recycles=1,
            diffusion_batch_size=1,
            device="cuda",
            dtype=dtype,
        )

        with torch.no_grad():
            with torch.autocast(device_type="cuda", dtype=dtype):
                outputs = model(
                    input=inputs["input"],
                    n_cycle=inputs["n_cycle"],
                    coord_atom_lvl_to_be_noised=inputs.get("coord_atom_lvl_to_be_noised"),
                )

        assert outputs["X_L"].device.type == "cuda"
        assert not torch.isnan(outputs["X_L"]).any()
        assert not torch.isnan(outputs["distogram"]).any()

        print(f"\nGPU forward pass successful:")
        print(f"  X_L shape: {outputs['X_L'].shape}")
        print(f"  distogram shape: {outputs['distogram'].shape}")


def save_baselines():
    """Generate and save baseline outputs for regression testing."""
    print("Generating baseline outputs...")

    for device_type in ["cpu", "cuda"]:
        if device_type == "cuda" and not torch.cuda.is_available():
            print(f"  Skipping {device_type} (not available)")
            continue

        device = torch.device(device_type)
        dtype = torch.bfloat16 if device_type == "cuda" else torch.float32
        baseline_name = f"reduced_model_{device_type}"

        print(f"\n  Generating {baseline_name}...")

        # Set seeds
        torch.manual_seed(42)
        np.random.seed(42)
        if device_type == "cuda":
            torch.cuda.manual_seed_all(42)

        # Create model
        model_kwargs = get_rf3_model_config(reduced=True)
        model = RF3(**model_kwargs).to(device=device, dtype=dtype)
        model.eval()

        # Create inputs
        inputs = create_test_inputs(
            n_tokens=30,
            n_atoms=120,
            n_msa=4,
            n_recycles=1,
            diffusion_batch_size=1,
            device=device_type,
            dtype=dtype,
            config=RF3Config(),
        )

        # Run model
        with torch.no_grad():
            with torch.autocast(device_type=device_type, dtype=dtype, enabled=(dtype == torch.bfloat16)):
                outputs = model(
                    input=inputs["input"],
                    n_cycle=inputs["n_cycle"],
                    coord_atom_lvl_to_be_noised=inputs.get("coord_atom_lvl_to_be_noised"),
                )

        # Save baseline
        baseline_path = BASELINE_DIR / baseline_name
        save_baseline_outputs(
            outputs,
            baseline_path,
            metadata={
                "device": device_type,
                "dtype": str(dtype),
                "n_tokens": 30,
                "n_atoms": 120,
                "seed": 42,
            },
        )

        print(f"    Saved to {baseline_path}")
        print(f"    X_L shape: {outputs['X_L'].shape}")
        print(f"    distogram shape: {outputs['distogram'].shape}")

    print("\nBaseline generation complete!")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--save-baselines", action="store_true", help="Generate and save baseline outputs")
    args = parser.parse_args()

    if args.save_baselines:
        save_baselines()
    else:
        pytest.main([__file__, "-v"])
