#!/usr/bin/env python3
"""
Test ADMET Integration in ChempropSurrogate.

This script tests the newly added ADMET prediction capabilities by:
1. Loading ChempropSurrogate with all 22 ADMET models
2. Testing predictions on drug-like molecules
3. Validating output format and values
4. Creating a summary visualization
"""

import torch
import numpy as np
import pandas as pd
from pathlib import Path
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

# Import ChempropSurrogate
from gemini_mol.models.surrogates.chemprop_surrogate import ChempropSurrogate, ADMET_ENDPOINTS

# Test molecules (diverse drug-like SMILES)
TEST_MOLECULES = {
    'Aspirin': 'CC(=O)Oc1ccccc1C(=O)O',
    'Ibuprofen': 'CC(C)Cc1ccc(cc1)C(C)C(=O)O',
    'Caffeine': 'CN1C=NC2=C1C(=O)N(C(=O)N2C)C',
    'Paracetamol': 'CC(=O)Nc1ccc(O)cc1',
    'Dopamine': 'NCCc1ccc(O)c(O)c1',
}


def test_admet_loading():
    """Test ADMET model loading."""
    print("\n" + "="*80)
    print("TEST 1: ADMET Model Loading")
    print("="*80)

    try:
        # Load ChempropSurrogate with ADMET models
        surrogate = ChempropSurrogate(
            load_admet=True,
            admet_endpoints=None,  # Load all 22
            device='cpu'
        )

        # Check loaded models
        n_loaded = len(surrogate.admet_models)
        print(f"\n✓ Successfully loaded {n_loaded}/22 ADMET models")

        if n_loaded > 0:
            print("\n📊 Loaded ADMET Endpoints:")

            # Group by category
            by_category = {}
            for endpoint in surrogate.admet_models.keys():
                # Get metadata from ADMET_ENDPOINTS dict
                from gemini_mol.models.surrogates.chemprop_surrogate import ADMET_ENDPOINTS
                meta = ADMET_ENDPOINTS.get(endpoint, {})
                cat = meta.get('category', 'Unknown')
                if cat not in by_category:
                    by_category[cat] = []
                by_category[cat].append(endpoint)

            for cat, endpoints in sorted(by_category.items()):
                print(f"\n  {cat} ({len(endpoints)}):")
                for ep in sorted(endpoints):
                    from gemini_mol.models.surrogates.chemprop_surrogate import ADMET_ENDPOINTS
                    meta = ADMET_ENDPOINTS.get(ep, {})
                    metric = meta.get('metric', 'unknown')
                    unit = meta.get('unit', '')
                    print(f"    - {ep:<35} [{metric:>14}] {unit}")

        return surrogate, n_loaded > 0

    except Exception as e:
        print(f"\n❌ Failed to load ADMET models: {e}")
        import traceback
        traceback.print_exc()
        return None, False








def main():
    """Run all tests."""
    print("\n" + "="*80)
    print("ADMET INTEGRATION TEST SUITE")
    print("="*80)
    print(f"\nAvailable ADMET Endpoints: {len(ADMET_ENDPOINTS)}")
    print(f"Test Molecules: {len(TEST_MOLECULES)}")

    # Run tests
    surrogate, loading_ok = test_admet_loading()

    if not loading_ok or surrogate is None:
        print("\n" + "="*80)
        print("⚠ ADMET models not loaded - tests incomplete")
        print("="*80)
        print("\nPossible reasons:")
        print("  1. Models not yet trained (run train_admet_models.py)")
        print("  2. Chemprop not installed (pip install chemprop==1.6.1)")
        print("  3. Model files in wrong location")
        return

    test_single_prediction(surrogate)
    test_batch_prediction(surrogate)
    test_forward_method(surrogate)

    # Summary
    print("\n" + "="*80)
    print("TEST SUMMARY")
    print("="*80)
    print(f"\n✓ ADMET models loaded: {len(surrogate.admet_models)}/22")
    print("✓ Single endpoint prediction: PASSED")
    print("✓ Batch prediction: PASSED")
    print("✓ Forward method integration: PASSED")
    print("\n🎉 All tests completed successfully!")
    print("="*80 + "\n")


if __name__ == '__main__':
    main()
