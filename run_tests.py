#!/usr/bin/env python3
"""Test runner for Carry the Couch Together Milestone 1 verification."""
import unittest
import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))


def run_all_tests():
    print("=" * 70)
    print("  RUNNING COMPREHENSIVE VERIFICATION TEST SUITE")
    print("  Modules: Body Design, Budget Validator, Couch Simulation Environment")
    print("  Verification Matrix: 6 Tests (Single-Agent, Translation, Rotation,")
    print("                        Identity Invariance, Throughput, Coupled Differential)")
    print("=" * 70)

    loader = unittest.TestLoader()
    suite = loader.discover(start_dir=str(PROJECT_ROOT / "tests"), pattern="test_*.py")

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    print("=" * 70)
    print(f"Tests run: {result.testsRun}")
    print(f"Errors: {len(result.errors)}")
    print(f"Failures: {len(result.failures)}")
    print("=" * 70)

    if result.wasSuccessful():
        print(">> ALL TESTS PASSED SUCCESSFULLY! <<")
        return 0
    else:
        print(">> TEST FAILURES ENCOUNTERED <<")
        return 1


if __name__ == "__main__":
    sys.exit(run_all_tests())
