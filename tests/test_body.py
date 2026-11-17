"""Unit tests for Body Design module and Creature Factory."""
import unittest
import tempfile
from pathlib import Path
import json

from src.body.design import BodyDesign, BOUNDS
from src.body.factory import CreatureFactory


class TestBodyDesign(unittest.TestCase):
    def setUp(self):
        self.valid_data = {
            "width": 0.5,
            "length": 0.6,
            "mass": 6.0,
            "push_force": 25.0,
            "grippy_faces": (0.8, 0.8, 0.8, 0.8),
            "sensing_range": 2.0,
        }
        self.body = BodyDesign.from_dict(self.valid_data)

    def test_valid_body_creation(self):
        self.assertAlmostEqual(self.body.width, 0.5)
        self.assertAlmostEqual(self.body.length, 0.6)
        self.assertAlmostEqual(self.body.mass, 6.0)
        self.assertAlmostEqual(self.body.push_force, 25.0)
        self.assertEqual(len(self.body.grippy_faces), 4)
        self.assertAlmostEqual(self.body.sensing_range, 2.0)

    def test_derived_properties(self):
        # Area = w * l = 0.5 * 0.6 = 0.3
        self.assertAlmostEqual(self.body.area, 0.3)
        # Rotational inertia = (1/12) * m * (w^2 + l^2) = (1/12) * 6.0 * (0.25 + 0.36) = 0.305
        expected_i = (1.0 / 12.0) * 6.0 * (0.5**2 + 0.6**2)
        self.assertAlmostEqual(self.body.rotational_inertia, expected_i)

    def test_invalid_bounds(self):
        # Width out of bounds
        with self.assertRaises(ValueError):
            BodyDesign(width=0.1, length=0.5, mass=5.0, push_force=20.0,
                       grippy_faces=(0.5, 0.5, 0.5, 0.5), sensing_range=2.0)
        with self.assertRaises(ValueError):
            BodyDesign(width=1.5, length=0.5, mass=5.0, push_force=20.0,
                       grippy_faces=(0.5, 0.5, 0.5, 0.5), sensing_range=2.0)

        # Mass out of bounds
        with self.assertRaises(ValueError):
            BodyDesign(width=0.5, length=0.5, mass=0.5, push_force=20.0,
                       grippy_faces=(0.5, 0.5, 0.5, 0.5), sensing_range=2.0)
        with self.assertRaises(ValueError):
            BodyDesign(width=0.5, length=0.5, mass=20.0, push_force=20.0,
                       grippy_faces=(0.5, 0.5, 0.5, 0.5), sensing_range=2.0)

        # Force out of bounds
        with self.assertRaises(ValueError):
            BodyDesign(width=0.5, length=0.5, mass=5.0, push_force=3.0,
                       grippy_faces=(0.5, 0.5, 0.5, 0.5), sensing_range=2.0)
        with self.assertRaises(ValueError):
            BodyDesign(width=0.5, length=0.5, mass=5.0, push_force=60.0,
                       grippy_faces=(0.5, 0.5, 0.5, 0.5), sensing_range=2.0)

        # Grippy faces invalid
        with self.assertRaises(ValueError):
            BodyDesign(width=0.5, length=0.5, mass=5.0, push_force=20.0,
                       grippy_faces=(0.5, 0.5, 0.5), sensing_range=2.0)
        with self.assertRaises(ValueError):
            BodyDesign(width=0.5, length=0.5, mass=5.0, push_force=20.0,
                       grippy_faces=(0.05, 0.5, 0.5, 0.5), sensing_range=2.0)

        # Sensing range out of bounds
        with self.assertRaises(ValueError):
            BodyDesign(width=0.5, length=0.5, mass=5.0, push_force=20.0,
                       grippy_faces=(0.5, 0.5, 0.5, 0.5), sensing_range=0.2)
        with self.assertRaises(ValueError):
            BodyDesign(width=0.5, length=0.5, mass=5.0, push_force=20.0,
                       grippy_faces=(0.5, 0.5, 0.5, 0.5), sensing_range=5.0)

    def test_serialization(self):
        d = self.body.to_dict()
        restored = BodyDesign.from_dict(d)
        self.assertEqual(self.body, restored)

        json_str = self.body.to_json()
        restored_json = BodyDesign.from_json(json_str)
        self.assertEqual(self.body, restored_json)

        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            self.body.to_file(tmp_path)
            from_file_body = BodyDesign.from_file(tmp_path)
            self.assertEqual(self.body, from_file_body)
        finally:
            if tmp_path.exists():
                tmp_path.unlink()

    def test_sha256_fingerprint(self):
        h1 = self.body.compute_sha256()
        h2 = BodyDesign.from_dict(self.valid_data).compute_sha256()
        self.assertEqual(h1, h2)

        # Different body produces different hash
        other_data = self.valid_data.copy()
        other_data["mass"] = 7.0
        other_body = BodyDesign.from_dict(other_data)
        self.assertNotEqual(h1, other_body.compute_sha256())

    def test_normalized_vector(self):
        vec = self.body.to_normalized_vector()
        self.assertEqual(len(vec), 9)
        for val in vec:
            self.assertTrue(0.0 <= val <= 1.0)


class TestCreatureFactory(unittest.TestCase):
    def setUp(self):
        self.body = BodyDesign(
            width=0.5,
            length=0.5,
            mass=5.0,
            push_force=20.0,
            grippy_faces=(0.7, 0.7, 0.7, 0.7),
            sensing_range=2.0,
        )

    def test_swarm_creation_valid(self):
        for n in [2, 4, 8, 12]:
            swarm = CreatureFactory.create_swarm(self.body, team_size=n)
            self.assertEqual(len(swarm), n)
            # Ensure every creature has identical fingerprint
            fingerprints = {c["fingerprint"] for c in swarm}
            self.assertEqual(len(fingerprints), 1)

    def test_swarm_creation_invalid_size(self):
        with self.assertRaises(ValueError):
            CreatureFactory.create_swarm(self.body, team_size=1)
        with self.assertRaises(ValueError):
            CreatureFactory.create_swarm(self.body, team_size=13)

    def test_homogeneity_audit_pass(self):
        swarm = CreatureFactory.create_swarm(self.body, team_size=6)
        passed, msg = CreatureFactory.audit_swarm_homogeneity(swarm)
        self.assertTrue(passed)
        self.assertIn("100% homogeneous", msg)

    def test_homogeneity_audit_fail_heterogeneous(self):
        swarm = CreatureFactory.create_swarm(self.body, team_size=4)
        # Taint creature 2
        swarm[2]["body"]["mass"] = 9.9
        swarm[2]["fingerprint"] = "tainted_hash"
        passed, msg = CreatureFactory.audit_swarm_homogeneity(swarm)
        self.assertFalse(passed)
        self.assertIn("differs", msg)

    def test_homogeneity_audit_fail_identity_input(self):
        swarm = CreatureFactory.create_swarm(self.body, team_size=4)
        # Inject identity input
        swarm[1]["has_identity_input"] = True
        passed, msg = CreatureFactory.audit_swarm_homogeneity(swarm)
        self.assertFalse(passed)
        self.assertIn("identity input", msg)


if __name__ == "__main__":
    unittest.main()
