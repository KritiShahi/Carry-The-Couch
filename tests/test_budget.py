"""Unit tests for Budget Module, constraint auditing, and candidate generator."""
import unittest
from pathlib import Path

from src.body.design import BodyDesign
from src.budget.checker import BudgetChecker, BudgetConfig
from src.budget.generator import BodyCandidateGenerator, ARCHETYPES


class TestBudgetChecker(unittest.TestCase):
    def setUp(self):
        self.cfg = BudgetConfig(
            c_mass=1.5,
            c_force=1.0,
            c_area=20.0,
            c_friction=5.0,
            c_sensing_sq=2.0,
            total_budget=100.0,
        )
        self.checker = BudgetChecker(self.cfg)

    def test_cost_calculation_exact(self):
        # Body: w=0.5, l=0.5, m=6.0, F=25.0, mu=(0.8, 0.8, 0.8, 0.8), r=2.0
        # mass_cost: 1.5 * 6.0 = 9.0
        # force_cost: 1.0 * 25.0 = 25.0
        # area_cost: 20.0 * 0.25 = 5.0
        # friction_cost: 5.0 * 3.2 = 16.0
        # sensing_cost: 2.0 * 4.0 = 8.0
        # total: 9 + 25 + 5 + 16 + 8 = 63.0
        body = BodyDesign(
            width=0.5,
            length=0.5,
            mass=6.0,
            push_force=25.0,
            grippy_faces=(0.8, 0.8, 0.8, 0.8),
            sensing_range=2.0,
        )
        cost = self.checker.calculate_cost(body)
        self.assertAlmostEqual(cost["mass_cost"], 9.0)
        self.assertAlmostEqual(cost["force_cost"], 25.0)
        self.assertAlmostEqual(cost["area_cost"], 5.0)
        self.assertAlmostEqual(cost["friction_cost"], 16.0)
        self.assertAlmostEqual(cost["sensing_cost"], 8.0)
        self.assertAlmostEqual(cost["total_cost"], 63.0)
        self.assertAlmostEqual(cost["remaining"], 37.0)

    def test_validate_pass(self):
        body = BodyDesign(
            width=0.5,
            length=0.5,
            mass=6.0,
            push_force=25.0,
            grippy_faces=(0.8, 0.8, 0.8, 0.8),
            sensing_range=2.0,
        )
        passed, msg = self.checker.validate(body)
        self.assertTrue(passed)
        self.assertIn("PASS", msg)

    def test_validate_reject_over_budget(self):
        # Create an expensive body that exceeds 100 units
        # m=15.0 -> 22.5
        # F=50.0 -> 50.0
        # w=1.0, l=1.0 -> area_cost = 20.0
        # mu=(1.5, 1.5, 1.5, 1.5) -> friction_cost = 5.0 * 6.0 = 30.0
        # r=3.0 -> sensing_cost = 2.0 * 9.0 = 18.0
        # total = 22.5 + 50.0 + 20.0 + 30.0 + 18.0 = 140.5 > 100.0
        expensive_body = BodyDesign(
            width=1.0,
            length=1.0,
            mass=15.0,
            push_force=50.0,
            grippy_faces=(1.5, 1.5, 1.5, 1.5),
            sensing_range=3.0,
        )
        passed, msg = self.checker.validate(expensive_body)
        self.assertFalse(passed)
        self.assertIn("REJECT", msg)
        self.assertIn("Budget exceeded", msg)

    def test_audit_entry(self):
        # Valid entry
        valid_dict = {
            "width": 0.5,
            "length": 0.5,
            "mass": 5.0,
            "push_force": 20.0,
            "grippy_faces": [0.7, 0.7, 0.7, 0.7],
            "sensing_range": 2.0,
        }
        passed, msg, breakdown = self.checker.audit_entry(valid_dict)
        self.assertTrue(passed)
        self.assertTrue(breakdown["total_cost"] <= 100.0)

        # Malformed entry
        bad_dict = {"width": 0.5}
        passed, msg, breakdown = self.checker.audit_entry(bad_dict)
        self.assertFalse(passed)
        self.assertIn("Malformed", msg)


class TestBodyCandidateGenerator(unittest.TestCase):
    def setUp(self):
        self.gen = BodyCandidateGenerator()
        self.checker = self.gen.checker

    def test_archetypes_all_valid(self):
        archetypes = self.gen.list_archetypes()
        self.assertIn("balanced", archetypes)
        self.assertIn("heavy_pusher", archetypes)
        self.assertIn("compact_steerer", archetypes)
        self.assertIn("grippy_fulcrum", archetypes)

        for name in archetypes:
            body = self.gen.get_archetype(name)
            passed, msg = self.checker.validate(body)
            self.assertTrue(passed, f"Archetype '{name}' failed validation: {msg}")

    def test_generate_random_valid(self):
        for seed in [1, 42, 123, 999]:
            candidate = self.gen.generate_random_valid(seed=seed)
            passed, msg = self.checker.validate(candidate)
            self.assertTrue(passed, f"Random candidate with seed {seed} failed validation: {msg}")

    def test_project_to_budget(self):
        expensive_body = BodyDesign(
            width=1.0,
            length=1.0,
            mass=15.0,
            push_force=50.0,
            grippy_faces=(1.5, 1.5, 1.5, 1.5),
            sensing_range=3.0,
        )
        # Verify it was initially over budget
        self.assertFalse(self.checker.validate(expensive_body)[0])

        # Project onto budget
        projected = self.gen.project_to_budget(expensive_body, target_ratio=0.95)
        passed, msg = self.checker.validate(projected)
        self.assertTrue(passed, f"Projected body failed validation: {msg}")


if __name__ == "__main__":
    unittest.main()
