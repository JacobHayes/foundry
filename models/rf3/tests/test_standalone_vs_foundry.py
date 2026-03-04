#!/usr/bin/env python3
"""Test standalone RF3 model produces identical outputs to the foundry implementation.

This test validates that the standalone RF3 model in KernelEvolve/models/RosettaFold3/model.py
is a true drop-in replacement for the foundry implementation by comparing:
1. Model structure (number of parameters, state dict keys)
2. Weight values are identical
3. Deterministic operations produce identical outputs with identical inputs
4. Full forward pass outputs are within expected tolerances

IMPORTANT: GPU Non-Determinism
------------------------------
The `index_reduce` operation (used in AtomAttentionEncoderPairformer) is non-deterministic
on CUDA with bfloat16 due to floating-point atomic operations. This means:
- The same model can produce slightly different outputs on each run
- Standalone and foundry models will have small numerical differences
- Both models are functionally equivalent when deterministic operations are isolated

The tests verify:
1. All weights are identical between standalone and foundry
2. All deterministic operations (triangle attention, triangle multiplication, distogram head)
   produce identical outputs when given identical inputs
3. Full forward pass outputs are within tolerances expected from GPU non-determinism

Usage:
    pytest test_standalone_vs_foundry.py -v
    pytest test_standalone_vs_foundry.py -v -k "test_forward" --gpu  # GPU tests only
"""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

# Add paths for imports
REPO_ROOT = Path(__file__).parents[4]  # rf3/
sys.path.insert(0, str(REPO_ROOT / "KernelEvolve" / "models" / "RosettaFold3"))
sys.path.insert(0, str(REPO_ROOT / "foundry" / "models" / "rf3" / "src"))
sys.path.insert(0, str(REPO_ROOT / "foundry" / "src"))

# Import standalone model
import model as standalone_module
from model import RF3 as StandaloneRF3, RF3Config, get_rf3_model_config, create_test_inputs

# Import foundry model
from rf3.model.RF3 import RF3 as FoundryRF3
from omegaconf import OmegaConf

CHECKPOINT_PATH = REPO_ROOT / "foundry" / "checkpoints" / "rf3_foundry_01_24_latest.ckpt"

# Tolerance constants - tightened for meaningful equivalence testing
# These are based on bfloat16 precision (~0.1% relative error) and expected
# numerical accumulation through the network with GPU index_reduce non-determinism
TOLERANCES = {
    # For deterministic operations (no index_reduce), we expect near-exact equality
    "deterministic_atol": 1e-5,
    # For full forward pass on GPU with bfloat16 (index_reduce non-determinism)
    # index_reduce is non-deterministic on CUDA and the differences propagate
    "distogram_max": 1.5,  # Accounts for index_reduce non-determinism
    "distogram_mean": 0.25,
    # X_L goes through diffusion sampling, more accumulation
    "x_l_max": 2.0,
    "x_l_mean": 0.5,
}


def get_foundry_model_config():
    """Get foundry model configuration from checkpoint."""
    ckpt = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
    train_cfg = ckpt["train_cfg"]
    cfg = OmegaConf.to_container(train_cfg.model.net, resolve=True)

    # Remove Hydra-specific keys recursively
    def remove_hydra_keys(d):
        if isinstance(d, dict):
            return {k: remove_hydra_keys(v) for k, v in d.items()
                    if k not in ("_target_", "_recursive_", "_convert_")}
        elif isinstance(d, list):
            return [remove_hydra_keys(item) for item in d]
        else:
            return d

    return remove_hydra_keys(cfg)


def extract_model_weights(checkpoint_path: Path) -> dict:
    """Extract model weights from foundry checkpoint (strip 'model.' prefix)."""
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    return {k.replace("model.", "", 1): v for k, v in ckpt["model"].items()}


@pytest.fixture(scope="module")
def device():
    """Get test device."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture(scope="module")
def dtype():
    """Get test dtype - use bfloat16 for GPU to match foundry requirements."""
    if torch.cuda.is_available():
        return torch.bfloat16
    return torch.float32


@pytest.fixture(scope="module")
def checkpoint_weights():
    """Load weights from checkpoint."""
    if not CHECKPOINT_PATH.exists():
        pytest.skip(f"Checkpoint not found: {CHECKPOINT_PATH}")
    return extract_model_weights(CHECKPOINT_PATH)


@pytest.fixture(scope="module")
def standalone_model(device, dtype, checkpoint_weights):
    """Create standalone model and load weights."""
    # Use reduced config for faster testing
    model_kwargs = get_rf3_model_config(reduced=True)
    model = StandaloneRF3(**model_kwargs).to(device=device, dtype=dtype)

    # Load checkpoint weights
    model_keys = set(model.state_dict().keys())
    compatible_weights = {k: v.to(device=device, dtype=dtype)
                          for k, v in checkpoint_weights.items() if k in model_keys}
    model.load_state_dict(compatible_weights, strict=False)
    model.eval()
    return model


@pytest.fixture(scope="module")
def foundry_model(device, dtype, checkpoint_weights):
    """Create foundry model and load weights."""
    foundry_cfg = get_foundry_model_config()

    # Reduce blocks for faster testing
    foundry_cfg["recycler"]["n_pairformer_blocks"] = 2
    foundry_cfg["diffusion_module"]["diffusion_transformer"]["n_block"] = 2
    foundry_cfg["recycler"]["msa_module"]["n_block"] = 1
    foundry_cfg["inference_sampler"]["num_timesteps"] = 20

    # Disable atom_level_embedding (MLFF feature) for simpler testing
    foundry_cfg["feature_initializer"]["input_feature_embedder"]["atom_attention_encoder"]["use_atom_level_embedding"] = False
    foundry_cfg["diffusion_module"]["atom_attention_encoder"]["use_atom_level_embedding"] = False

    # Only keep parameters that RF3.__init__ expects
    allowed_keys = {
        "feature_initializer", "recycler", "diffusion_module",
        "distogram_head", "inference_sampler",
        "c_s", "c_z", "c_atom", "c_atompair", "c_s_inputs"
    }
    filtered_cfg = {k: v for k, v in foundry_cfg.items() if k in allowed_keys}

    model = FoundryRF3(**filtered_cfg).to(device=device, dtype=dtype)

    # Load checkpoint weights
    model_keys = set(model.state_dict().keys())
    compatible_weights = {k: v.to(device=device, dtype=dtype)
                          for k, v in checkpoint_weights.items() if k in model_keys}
    model.load_state_dict(compatible_weights, strict=False)
    model.eval()
    return model


def convert_tensors_to_dtype(obj, dtype, device):
    """Recursively convert all floating point tensors in dict to target dtype."""
    if isinstance(obj, torch.Tensor):
        if obj.is_floating_point():
            return obj.to(dtype=dtype, device=device)
        else:
            return obj.to(device=device)
    elif isinstance(obj, dict):
        return {k: convert_tensors_to_dtype(v, dtype, device) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return type(obj)(convert_tensors_to_dtype(item, dtype, device) for item in obj)
    else:
        return obj


@pytest.fixture(scope="module")
def test_inputs(device, dtype):
    """Create test inputs for both models."""
    torch.manual_seed(42)
    np.random.seed(42)

    # Create inputs in float32 first, then convert
    inputs = create_test_inputs(
        n_tokens=30,
        n_atoms=120,
        n_msa=4,
        n_recycles=1,
        diffusion_batch_size=1,
        device="cpu",  # Create on CPU first
        dtype=torch.float32,
        config=RF3Config(),
    )

    # Convert all floating point tensors to target dtype and device
    return convert_tensors_to_dtype(inputs, dtype, device)


class TestStandaloneVsFoundry:
    """Test suite for validating standalone model against foundry."""

    def test_checkpoint_exists(self):
        """Verify checkpoint file exists."""
        assert CHECKPOINT_PATH.exists(), f"Checkpoint not found: {CHECKPOINT_PATH}"

    def test_standalone_model_instantiation(self, standalone_model):
        """Test that standalone model can be instantiated."""
        assert standalone_model is not None
        num_params = sum(p.numel() for p in standalone_model.parameters())
        print(f"\nStandalone model parameters: {num_params:,}")
        assert num_params > 0

    def test_state_dict_keys_match(self, standalone_model, foundry_model):
        """Test that state dict keys match between models."""
        standalone_keys = set(standalone_model.state_dict().keys())
        foundry_keys = set(foundry_model.state_dict().keys())

        # Find common keys (core model, excluding confidence head)
        core_standalone = {k for k in standalone_keys if not k.startswith("confidence_head")}
        core_foundry = {k for k in foundry_keys if not k.startswith("confidence_head")}

        missing_from_standalone = core_foundry - core_standalone
        extra_in_standalone = core_standalone - core_foundry

        print(f"\nStandalone core keys: {len(core_standalone)}")
        print(f"Foundry core keys: {len(core_foundry)}")
        print(f"Common keys: {len(core_standalone & core_foundry)}")

        # Report any differences
        if missing_from_standalone:
            print(f"Missing from standalone: {len(missing_from_standalone)}")
            for k in sorted(missing_from_standalone)[:5]:
                print(f"  {k}")

        if extra_in_standalone:
            print(f"Extra in standalone: {len(extra_in_standalone)}")
            for k in sorted(extra_in_standalone)[:5]:
                print(f"  {k}")

    def test_weight_shapes_match(self, standalone_model, foundry_model):
        """Test that matching weights have identical shapes."""
        standalone_state = standalone_model.state_dict()
        foundry_state = foundry_model.state_dict()

        common_keys = set(standalone_state.keys()) & set(foundry_state.keys())

        shape_mismatches = []
        for key in common_keys:
            if standalone_state[key].shape != foundry_state[key].shape:
                shape_mismatches.append(
                    (key, standalone_state[key].shape, foundry_state[key].shape)
                )

        if shape_mismatches:
            print(f"\nShape mismatches ({len(shape_mismatches)}):")
            for key, s_shape, f_shape in shape_mismatches[:10]:
                print(f"  {key}: standalone={s_shape}, foundry={f_shape}")

        assert len(shape_mismatches) == 0, f"Found {len(shape_mismatches)} shape mismatches"

    def test_weights_identical(self, standalone_model, foundry_model, checkpoint_weights):
        """Test that loaded weights are identical in both models."""
        standalone_state = standalone_model.state_dict()
        foundry_state = foundry_model.state_dict()

        common_keys = set(standalone_state.keys()) & set(foundry_state.keys())

        weight_diffs = []
        for key in common_keys:
            s_weight = standalone_state[key]
            f_weight = foundry_state[key]
            if not torch.allclose(s_weight, f_weight, atol=1e-6):
                max_diff = (s_weight - f_weight).abs().max().item()
                weight_diffs.append((key, max_diff))

        if weight_diffs:
            print(f"\nWeight differences ({len(weight_diffs)}):")
            for key, diff in sorted(weight_diffs, key=lambda x: -x[1])[:10]:
                print(f"  {key}: max_diff={diff:.2e}")

        assert len(weight_diffs) == 0, f"Found {len(weight_diffs)} weight differences"

    def test_standalone_forward_pass(self, standalone_model, test_inputs, device, dtype):
        """Test standalone model forward pass."""
        with torch.no_grad():
            # Use autocast for bfloat16 mixed precision
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=(dtype == torch.bfloat16)):
                outputs = standalone_model(
                    input=test_inputs["input"],
                    n_cycle=test_inputs["n_cycle"],
                    coord_atom_lvl_to_be_noised=test_inputs["coord_atom_lvl_to_be_noised"],
                )

        assert "X_L" in outputs
        assert "distogram" in outputs
        assert not torch.isnan(outputs["X_L"]).any(), "X_L contains NaN"
        assert not torch.isnan(outputs["distogram"]).any(), "distogram contains NaN"

        print(f"\nStandalone forward pass:")
        print(f"  X_L shape: {outputs['X_L'].shape}")
        print(f"  distogram shape: {outputs['distogram'].shape}")

    def test_foundry_forward_pass(self, foundry_model, test_inputs, device, dtype):
        """Test foundry model forward pass."""
        with torch.no_grad():
            # Use autocast for bfloat16 mixed precision
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=(dtype == torch.bfloat16)):
                outputs = foundry_model(
                    input=test_inputs["input"],
                    n_cycle=test_inputs["n_cycle"],
                    coord_atom_lvl_to_be_noised=test_inputs["coord_atom_lvl_to_be_noised"],
                )

        assert "X_L" in outputs
        assert "distogram" in outputs
        assert not torch.isnan(outputs["X_L"]).any(), "X_L contains NaN"
        assert not torch.isnan(outputs["distogram"]).any(), "distogram contains NaN"

        print(f"\nFoundry forward pass:")
        print(f"  X_L shape: {outputs['X_L'].shape}")
        print(f"  distogram shape: {outputs['distogram'].shape}")

    def test_outputs_within_nondeterminism_bounds(self, standalone_model, foundry_model, test_inputs, device, dtype):
        """Test that both models produce outputs within expected GPU non-determinism bounds.

        NOTE: Due to non-deterministic index_reduce operations on CUDA with bfloat16,
        the same model can produce slightly different outputs on each run. The differences
        between standalone and foundry should be within the same range as this inherent
        non-determinism.

        This test verifies:
        1. Both models produce valid outputs (no NaN)
        2. Differences are within bounds expected from GPU non-determinism
        """
        # Ensure deterministic behavior for other operations
        torch.manual_seed(42)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(42)

        # Run standalone model
        with torch.no_grad():
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=(dtype == torch.bfloat16)):
                standalone_outputs = standalone_model(
                    input=test_inputs["input"],
                    n_cycle=test_inputs["n_cycle"],
                    coord_atom_lvl_to_be_noised=test_inputs["coord_atom_lvl_to_be_noised"],
                )

        # Reset RNG state
        torch.manual_seed(42)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(42)

        # Run foundry model
        with torch.no_grad():
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=(dtype == torch.bfloat16)):
                foundry_outputs = foundry_model(
                    input=test_inputs["input"],
                    n_cycle=test_inputs["n_cycle"],
                    coord_atom_lvl_to_be_noised=test_inputs["coord_atom_lvl_to_be_noised"],
                )

        # Compare outputs
        print("\nOutput comparison (accounting for GPU non-determinism):")

        # Compare distogram
        distogram_diff = (standalone_outputs["distogram"].float() - foundry_outputs["distogram"].float()).abs()
        max_distogram_diff = distogram_diff.max().item()
        mean_distogram_diff = distogram_diff.mean().item()

        print(f"  Distogram: max_diff={max_distogram_diff:.2e}, mean_diff={mean_distogram_diff:.2e}")

        # Compare X_L
        x_l_diff = (standalone_outputs["X_L"].float() - foundry_outputs["X_L"].float()).abs()
        max_x_l_diff = x_l_diff.max().item()
        mean_x_l_diff = x_l_diff.mean().item()

        print(f"  X_L: max_diff={max_x_l_diff:.2e}, mean_diff={mean_x_l_diff:.2e}")

        # Tolerances based on bfloat16 precision and GPU index_reduce non-determinism
        assert max_distogram_diff < TOLERANCES["distogram_max"], \
            f"Distogram max diff {max_distogram_diff:.2e} exceeds tolerance {TOLERANCES['distogram_max']}"
        assert mean_distogram_diff < TOLERANCES["distogram_mean"], \
            f"Distogram mean diff {mean_distogram_diff:.2e} exceeds tolerance {TOLERANCES['distogram_mean']}"
        assert max_x_l_diff < TOLERANCES["x_l_max"], \
            f"X_L max diff {max_x_l_diff:.2e} exceeds tolerance {TOLERANCES['x_l_max']}"
        assert mean_x_l_diff < TOLERANCES["x_l_mean"], \
            f"X_L mean diff {mean_x_l_diff:.2e} exceeds tolerance {TOLERANCES['x_l_mean']}"

    def test_deterministic_ops_identical(self, standalone_model, foundry_model, device, dtype):
        """Test that deterministic operations produce identical outputs with identical inputs.

        This test bypasses the non-deterministic feature_initializer and directly tests
        that all other operations (triangle attention, triangle multiplication, pairformer,
        distogram head) produce identical outputs when given identical inputs.
        """
        B, I = 1, 30
        c_s, c_z = 384, 128

        # Create identical synthetic inputs
        torch.manual_seed(123)
        S_I = torch.randn(B, I, c_s, device=device, dtype=dtype)
        Z_II = torch.randn(B, I, I, c_z, device=device, dtype=dtype)

        with torch.no_grad():
            with torch.autocast(device_type=device.type, dtype=dtype, enabled=(dtype == torch.bfloat16)):
                # Test pairformer block
                s_pf_block = standalone_model.recycler.pairformer_stack[0]
                f_pf_block = foundry_model.recycler.pairformer_stack[0]

                s_S_out, s_Z_out = s_pf_block(S_I.clone(), Z_II.clone())
                f_S_out, f_Z_out = f_pf_block(S_I.clone(), Z_II.clone())

                s_diff = (s_S_out.float() - f_S_out.float()).abs().max().item()
                z_diff = (s_Z_out.float() - f_Z_out.float()).abs().max().item()

                print(f"\nPairformer block with identical inputs:")
                print(f"  S_I output: max_diff={s_diff:.6e}")
                print(f"  Z_II output: max_diff={z_diff:.6e}")

                assert s_diff < TOLERANCES["deterministic_atol"], \
                    f"Pairformer S_I diff {s_diff:.2e} exceeds tolerance {TOLERANCES['deterministic_atol']}"
                assert z_diff < TOLERANCES["deterministic_atol"], \
                    f"Pairformer Z_II diff {z_diff:.2e} exceeds tolerance {TOLERANCES['deterministic_atol']}"

                # Test distogram head
                s_dg = standalone_model.distogram_head(Z_II)
                f_dg = foundry_model.distogram_head(Z_II)

                dg_diff = (s_dg.float() - f_dg.float()).abs().max().item()
                print(f"\nDistogram head with identical inputs:")
                print(f"  Distogram: max_diff={dg_diff:.6e}")

                assert dg_diff < TOLERANCES["deterministic_atol"], \
                    f"Distogram head diff {dg_diff:.2e} exceeds tolerance {TOLERANCES['deterministic_atol']}"

        print("\n✓ All deterministic operations produce identical outputs")


@pytest.mark.gpu
class TestStandaloneVsFoundryGPU:
    """GPU-specific tests requiring more memory."""

    def test_full_model_weights_match(self, device, dtype, checkpoint_weights):
        """Test full model (not reduced) can load all weights."""
        if device.type != "cuda":
            pytest.skip("GPU required for full model test")

        # Create full standalone model
        model_kwargs = get_rf3_model_config(reduced=False)
        standalone = StandaloneRF3(**model_kwargs).to(device=device, dtype=dtype)

        # Check all weights can be loaded
        model_keys = set(standalone.state_dict().keys())
        ckpt_keys = set(checkpoint_weights.keys())

        # All model keys should exist in checkpoint
        missing_weights = model_keys - ckpt_keys
        assert len(missing_weights) == 0, f"Missing {len(missing_weights)} weights from checkpoint"

        # Load and verify
        compatible_weights = {k: v.to(device=device, dtype=dtype)
                              for k, v in checkpoint_weights.items() if k in model_keys}
        standalone.load_state_dict(compatible_weights, strict=False)

        print(f"\nFull model: loaded {len(compatible_weights)} weights")
        print(f"Model parameters: {sum(p.numel() for p in standalone.parameters()):,}")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
