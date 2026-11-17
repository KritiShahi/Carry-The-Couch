"""Budget Module and Automated Constraint Checking for Carry the Couch Together."""
from dataclasses import dataclass, asdict
import json
from pathlib import Path
from typing import Dict, Any, Tuple, Optional
import sys

# Ensure local imports work reliably
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from src.body.design import BodyDesign, BOUNDS


@dataclass
class BudgetConfig:
    """Resource budget cost coefficients and upper ceiling."""
    c_mass: float = 1.5           # Cost per kg of creature mass
    c_force: float = 1.0          # Cost per Newton of maximum push force
    c_area: float = 20.0          # Cost per m^2 of planar footprint
    c_friction: float = 5.0       # Cost per unit of friction coefficient
    c_sensing_sq: float = 2.0     # Quadratic cost per meter of sensing range (scales with sensing area)
    total_budget: float = 100.0   # Hard budget limit B_total

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BudgetConfig":
        return cls(
            c_mass=float(data.get("c_mass", 1.5)),
            c_force=float(data.get("c_force", 1.0)),
            c_area=float(data.get("c_area", 20.0)),
            c_friction=float(data.get("c_friction", 5.0)),
            c_sensing_sq=float(data.get("c_sensing_sq", 2.0)),
            total_budget=float(data.get("total_budget", 100.0)),
        )

    @classmethod
    def from_file(cls, path: str) -> "BudgetConfig":
        content = Path(path).read_text(encoding="utf-8")
        return cls.from_dict(json.loads(content))


class BudgetChecker:
    """Automated constraint checking and budget accounting for candidate bodies."""

    def __init__(self, config: Optional[BudgetConfig] = None):
        self.cfg = config or BudgetConfig()

    def calculate_cost(self, body: BodyDesign) -> Dict[str, float]:
        """Calculates itemized costs and remaining budget for a BodyDesign.
        
        Formula:
            C(b) = c_m*m + c_F*F + c_A*(w*l) + c_mu*(sum(mu)) + c_r*(r^2)
        """
        cost_m = self.cfg.c_mass * body.mass
        cost_f = self.cfg.c_force * body.push_force
        cost_a = self.cfg.c_area * body.area
        cost_mu = self.cfg.c_friction * sum(body.grippy_faces)
        cost_r = self.cfg.c_sensing_sq * (body.sensing_range ** 2)

        total = cost_m + cost_f + cost_a + cost_mu + cost_r
        remaining = self.cfg.total_budget - total

        return {
            "mass_cost": round(cost_m, 4),
            "force_cost": round(cost_f, 4),
            "area_cost": round(cost_a, 4),
            "friction_cost": round(cost_mu, 4),
            "sensing_cost": round(cost_r, 4),
            "total_cost": round(total, 4),
            "budget_limit": round(self.cfg.total_budget, 4),
            "remaining": round(remaining, 4),
        }

    def validate(self, body: BodyDesign) -> Tuple[bool, str]:
        """Strict evaluation check.
        
        Returns:
            (True, "PASS") if body satisfies all physical bounds and budget.
            (False, "<reason>") if body violates any constraint.
        """
        try:
            body.validate()
        except ValueError as e:
            return False, f"REJECT: Physical bound violation: {e}"

        cost_info = self.calculate_cost(body)
        total = cost_info["total_cost"]

        # Tolerance for floating point precision: 1e-4
        if total > self.cfg.total_budget + 1e-4:
            excess = total - self.cfg.total_budget
            return False, (
                f"REJECT: Budget exceeded by {excess:.3f} units. "
                f"Total Cost: {total:.3f} > Budget Limit: {self.cfg.total_budget:.1f}"
            )

        return True, f"PASS: Body design valid within budget (Total Cost: {total:.2f}/{self.cfg.total_budget:.1f})"

    def audit_entry(self, body_config_dict: Dict[str, Any]) -> Tuple[bool, str, Dict[str, Any]]:
        """Complete evaluator entry audit: loads, validates bounds, and audits budget.
        
        Returns:
            (is_valid, message, cost_breakdown)
        """
        try:
            body = BodyDesign.from_dict(body_config_dict)
        except Exception as e:
            return False, f"REJECT: Malformed body configuration: {e}", {}

        is_valid, msg = self.validate(body)
        cost_breakdown = self.calculate_cost(body)
        return is_valid, msg, cost_breakdown
