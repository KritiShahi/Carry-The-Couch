"""Creature Factory and Swarm Homogeneity Engine for Carry the Couch Together."""
from typing import List, Dict, Any, Tuple
from .design import BodyDesign


class CreatureFactory:
    """Instantiates and verifies homogeneous creature swarms.
    
    Ensures all creatures in a team are identical copies of one BodyDesign
    with zero creature identity inputs or parameter variations.
    """

    @staticmethod
    def create_swarm(body: BodyDesign, team_size: int) -> List[Dict[str, Any]]:
        """Creates a team of N identical creatures from a single BodyDesign.
        
        Args:
            body: The validated BodyDesign morphology.
            team_size: Swarm size N in [2, 12].
            
        Returns:
            List of N identical creature configuration dictionaries.
        """
        if not (2 <= team_size <= 12):
            raise ValueError(f"team_size ({team_size}) must be between 2 and 12 creatures")

        body.validate()
        fingerprint = body.compute_sha256()

        swarm = []
        for i in range(team_size):
            # All agents receive exact identical physical parameters
            creature_spec = {
                "body": body.to_dict(),
                "fingerprint": fingerprint,
                "shape": "box",
                "width": body.width,
                "length": body.length,
                "mass": body.mass,
                "u_range": body.push_force,
                "rotational_inertia": body.rotational_inertia,
                "grippy_faces": {
                    "front": body.grippy_faces[0],
                    "back": body.grippy_faces[1],
                    "left": body.grippy_faces[2],
                    "right": body.grippy_faces[3],
                },
                "sensing_range": body.sensing_range,
                # Explicitly verify NO identity inputs or distinct indices
                "has_identity_input": False,
            }
            swarm.append(creature_spec)

        return swarm

    @staticmethod
    def audit_swarm_homogeneity(swarm: List[Dict[str, Any]]) -> Tuple[bool, str]:
        """Audits a swarm to ensure 100% parameter homogeneity.
        
        Used by the evaluator to reject entries that introduce heterogeneous
        creatures or identity inputs.
        """
        if not swarm:
            return False, "Swarm is empty"
        if not (2 <= len(swarm) <= 12):
            return False, f"Swarm size ({len(swarm)}) is outside allowed range [2, 12]"

        reference_fingerprint = swarm[0].get("fingerprint")
        if not reference_fingerprint:
            return False, "Creature 0 is missing morphology fingerprint"

        for idx, creature in enumerate(swarm):
            # Check fingerprint parity
            if creature.get("fingerprint") != reference_fingerprint:
                return False, f"Creature {idx} fingerprint differs from creature 0 (heterogeneous swarm rejected)"

            # Check identity flag
            if creature.get("has_identity_input", False):
                return False, f"Creature {idx} contains an identity input (rejected)"

            # Verify physical dimensions match exactly
            ref_body = swarm[0]["body"]
            curr_body = creature["body"]
            for attr in ["width", "length", "mass", "push_force", "sensing_range"]:
                if ref_body[attr] != curr_body[attr]:
                    return False, f"Creature {idx} {attr} ({curr_body[attr]}) != creature 0 ({ref_body[attr]})"

            if ref_body["grippy_faces"] != curr_body["grippy_faces"]:
                return False, f"Creature {idx} grippy_faces differ from creature 0"

        return True, "PASS: Swarm is 100% homogeneous with zero identity inputs"
