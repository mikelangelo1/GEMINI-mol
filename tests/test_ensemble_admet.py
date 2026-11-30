#!/usr/bin/env python3
"""
Test SurrogateModelEnsemble with ADMET integration.

Verifies:
1. Ensemble initialization with load_admet=True
2. predict_properties() returns admet_composite + admet_endpoints
3. Composite score calculation with weighted aggregation
4. profile_admet() comprehensive reporting
"""

import torch
import numpy as np
from pathlib import Path

from gemini_mol.models.surrogates.ensemble import SurrogateModelEnsemble

# Test molecules
TEST_SMILES = [
    'CC(=O)Oc1ccccc1C(=O)O',  # Aspirin
    'CC(C)Cc1ccc(cc1)C(C)C(=O)O',  # Ibuprofen
    'CN1C=NC2=C1C(=O)N(C(=O)N2C)C',  # Caffeine
]

def test_ensemble_initialization():
    """Test ensemble loads ADMET models correctly."""
    print("\n" + "="*80)
    print("TEST 1: Ensemble Initialization with ADMET")
    print("="*80)

    try:
        ensemble = SurrogateModelEnsemble(
            chemprop_qed_path='models/chemprop_surrogates/QM9/qed',
            chemprop_sa_path='models/chemprop_surrogates/QM9/sa',
            load_admet=True,
            admet_endpoints=None,  # All 22
            admet_aggregation='weighted',
            device='cpu'
        )

        n_admet = ensemble.chemprop.num_admet_endpoints
        print(f"\n✓ Ensemble initialized successfully")
        print(f"  - QED models: {len(ensemble.chemprop.qed_models) if ensemble.chemprop.qed_models else 0}")
        print(f"  - SA models: {len(ensemble.chemprop.sa_models) if ensemble.chemprop.sa_models else 0}")
        print(f"  - ADMET endpoints: {n_admet}/22")
        print(f"  - ADMET aggregation: {ensemble.admet_aggregation}")

        return ensemble, True

    except Exception as e:
        print(f"\n❌ Initialization failed: {e}")
        import traceback
        traceback.print_exc()
        return None, False










def main():
    """Run all tests."""
    print("\n" + "="*80)
    print("SURROGATE ENSEMBLE ADMET INTEGRATION TEST")
    print("="*80)

    results = {}

    ensemble, init_ok = test_ensemble_initialization()
    results['initialization'] = init_ok

    if init_ok:
        results['predict_properties'] = test_predict_properties(ensemble)
        results['composite_score'] = test_composite_score_direct(ensemble)
        results['profile_admet'] = test_profile_admet(ensemble)
        results['property_multiplier'] = test_property_multiplier(ensemble)

    # Summary
    print("\n" + "="*80)
    print("TEST SUMMARY")
    print("="*80)

    for test_name, passed in results.items():
        status = "✓ PASSED" if passed else "❌ FAILED"
        print(f"  {test_name:<25} {status}")

    all_passed = all(results.values())
    if all_passed:
        print("\n🎉 All tests passed!")
    else:
        print("\n⚠ Some tests failed")

    print("="*80 + "\n")


if __name__ == '__main__':
    main()
