"""Body Candidate Generator and Archetype Library for Carry the Couch Together."""
import random
from typing import Dict, List, Optional
from pathlib import Path
import sys

# Ensure local imports work reliably
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.body.design import BodyDesign, BOUNDS
from src.budget.checker import BudgetChecker, BudgetConfig


# Library of standard morphology archetypes mapping to different swarm strategies
ARCHETYPES: Dict[str, Dict] = {
    "balanced": {
        "width": 0.5,
        "length": 0.5,
        "mass": 6.0,
        "push_force": 25.0,
        "grippy_faces": (0.8, 0.8, 0.8, 0.8),
        "sensing_range": 2.0,
        "description": "Generalist all-rounder balancing footprint, force, grip and sensing."
    },
    "heavy_pusher": {
        "width": 0.6,
        "length": 0.6,
        "mass": 12.0,
        "push_force": 45.0,
        "grippy_faces": (0.9, 0.2, 0.2, 0.2),
        "sensing_range": 1.2,
        "description": "Maximized linear push force and mass, specialized front grip, minimal sensing."
    },
    "compact_steerer": {
        "width": 0.3,
        "length": 0.3,
        "mass": 2.5,
        "push_force": 18.0,
        "grippy_faces": (0.6, 0.6, 0.6, 0.6),
        "sensing_range": 3.5,
        "description": "Compact footprint, wide sensing radius, low crowding penalty for large swarms."
    },
    "grippy_fulcrum": {
        "width": 0.4,
        "length": 0.5,
        "mass": 5.0,
        "push_force": 20.0,
        "grippy_faces": (1.5, 0.2, 1.4, 1.4),
        "sensing_range": 1.8,
        "description": "Maximum friction on front and sides, acting as rotational pivot for gate turns."
    }
}


class BodyCandidateGenerator:
    """Generates valid candidate creature bodies for training, search, and benchmarking."""

    def __init__(self, config: Optional[BudgetConfig] = None):
        self.checker = BudgetChecker(config)
        self.cfg = self.checker.cfg

    @staticmethod
    def list_archetypes() -> List[str]:
        """Returns the list of available archetype names."""
        return list(ARCHETYPES.keys())

    @staticmethod
    def get_archetype(name: str) -> BodyDesign:
        """Retrieves a pre-configured, budget-compliant morphology archetype."""
        if name not in ARCHETYPES:
            raise KeyError(f"Unknown archetype '{name}'. Available: {list(ARCHETYPES.keys())}")
        
        data = ARCHETYPES[name].copy()
        data.pop("description", None)
        return BodyDesign(
            width=data["width"],
            length=data["length"],
            mass=data["mass"],
            push_force=data["push_force"],
            grippy_faces=data["grippy_faces"],
            sensing_range=data["sensing_range"]
        )

    def generate_random_valid(
        self,
        seed: Optional[int] = None,
        target_budget_ratio: float = 0.90
    ) -> BodyDesign:
        """Generates a random valid BodyDesign that complies with budget constraints.
        
        Args:
            seed: Optional random seed for deterministic sampling.
            target_budget_ratio: Target cost ratio in (0, 1] relative to B_total.
            
        Returns:
            A validated, budget-compliant BodyDesign instance.
        """
        rng = random.Random(seed) if seed is not None else random

        for attempt in range(100):
            w = rng.uniform(*BOUNDS["width"])
            l = rng.uniform(*BOUNDS["length"])
            m = rng.uniform(*BOUNDS["mass"])
            f = rng.uniform(*BOUNDS["push_force"])
            mu = tuple(rng.uniform(*BOUNDS["friction_face"]) for _ in range(4))
            r = rng.uniform(*BOUNDS["sensing_range"])

            candidate = BodyDesign(
                width=round(w, 2),
                length=round(l, 2),
                mass=round(m, 1),
                push_force=round(f, 1),
                grippy_faces=tuple(round(x, 2) for x in mu),
                sensing_range=round(r, 2)
            )

            is_valid, _ = self.checker.validate(candidate)
            if is_valid:
                return candidate
            
            # If over budget, project onto budget boundary
            projected = self.project_to_budget(candidate, target_ratio=target_budget_ratio)
            is_valid_proj, _ = self.checker.validate(projected)
            if is_valid_proj:
                return projected

        # Fallback to balanced archetype if sampling fails
        return self.get_archetype("balanced")

    def project_to_budget(
        self,
        body: BodyDesign,
        target_ratio: float = 0.95,
        max_iters: int = 10
    ) -> BodyDesign:
        """Projects an over-budget BodyDesign back into the feasible budget envelope.
        
        Scales continuous parameters toward their lower bounds until C(b) <= target_budget.
        """
        target_budget = self.cfg.total_budget * target_ratio
        current_cost = self.checker.calculate_cost(body)["total_cost"]
        if current_cost <= target_budget and self.checker.validate(body)[0]:
            return body

        w_min, _ = BOUNDS["width"]
        l_min, _ = BOUNDS["length"]
        m_min, _ = BOUNDS["mass"]
        f_min, _ = BOUNDS["push_force"]
        mu_min, _ = BOUNDS["friction_face"]
        r_min, _ = BOUNDS["sensing_range"]

        curr_w, curr_l = body.width, body.length
        curr_m = body.mass
        curr_f = body.push_force
        curr_mu = list(body.grippy_faces)
        curr_r = body.sensing_range

        for _ in range(max_iters):
            candidate = BodyDesign(curr_w, curr_l, curr_m, curr_f, tuple(curr_mu), curr_r)
            current_cost = self.checker.calculate_cost(candidate)["total_cost"]

            if current_cost <= target_budget:
                return candidate

            ratio = target_budget / current_cost
            factor = min(0.92, ratio)

            # Contract excess towards lower bounds (using sqrt factor for quadratic area and sensing)
            curr_w = max(w_min, round(w_min + (curr_w - w_min) * (factor ** 0.5), 2))
            curr_l = max(l_min, round(l_min + (curr_l - l_min) * (factor ** 0.5), 2))
            curr_m = max(m_min, round(m_min + (curr_m - m_min) * factor, 1))
            curr_f = max(f_min, round(f_min + (curr_f - f_min) * factor, 1))
            curr_mu = [max(mu_min, round(mu_min + (u - mu_min) * factor, 2)) for u in curr_mu]
            curr_r = max(r_min, round(r_min + (curr_r - r_min) * (factor ** 0.5), 2))

        final_candidate = BodyDesign(curr_w, curr_l, curr_m, curr_f, tuple(curr_mu), curr_r)
        if not self.checker.validate(final_candidate)[0]:
            return self.get_archetype("balanced")
        return final_candidate
