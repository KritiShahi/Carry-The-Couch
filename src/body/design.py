"""Parametric Box Creature Morphology and Schema for Carry the Couch Together."""
from dataclasses import dataclass, asdict, field
import hashlib
import json
from pathlib import Path
from typing import Dict, Any, Tuple, Union, List


# Physical attribute bounds defined in project specification
BOUNDS = {
    "width": (0.2, 1.2),           # meters
    "length": (0.2, 1.2),          # meters
    "mass": (1.0, 15.0),           # kg
    "push_force": (5.0, 50.0),      # N
    "friction_face": (0.1, 1.5),   # friction coefficient per face
    "sensing_range": (0.5, 4.0),   # meters
}


@dataclass(frozen=True)
class BodyDesign:
    """Parametric box creature morphology.
    
    All creatures in a swarm are exact physical copies of this single design.
    """
    width: float
    length: float
    mass: float
    push_force: float
    grippy_faces: Tuple[float, float, float, float]  # (front, back, left, right)
    sensing_range: float

    def __post_init__(self):
        self.validate()

    def validate(self) -> None:
        """Validates all attributes against hard physical bounds."""
        # Width check
        w_min, w_max = BOUNDS["width"]
        if not (w_min <= self.width <= w_max):
            raise ValueError(f"width ({self.width}) must be in [{w_min}, {w_max}] m")

        # Length check
        l_min, l_max = BOUNDS["length"]
        if not (l_min <= self.length <= l_max):
            raise ValueError(f"length ({self.length}) must be in [{l_min}, {l_max}] m")

        # Mass check
        m_min, m_max = BOUNDS["mass"]
        if not (m_min <= self.mass <= m_max):
            raise ValueError(f"mass ({self.mass}) must be in [{m_min}, {m_max}] kg")

        # Push force check
        f_min, f_max = BOUNDS["push_force"]
        if not (f_min <= self.push_force <= f_max):
            raise ValueError(f"push_force ({self.push_force}) must be in [{f_min}, {f_max}] N")

        # Grippy faces check (front, back, left, right)
        if len(self.grippy_faces) != 4:
            raise ValueError(
                f"grippy_faces must have exactly 4 elements (front, back, left, right), got {len(self.grippy_faces)}"
            )
        mu_min, mu_max = BOUNDS["friction_face"]
        for idx, (face_name, mu) in enumerate(zip(["front", "back", "left", "right"], self.grippy_faces)):
            if not (mu_min <= mu <= mu_max):
                raise ValueError(
                    f"grippy_faces[{idx}] ({face_name}={mu}) must be in [{mu_min}, {mu_max}]"
                )

        # Sensing range check
        r_min, r_max = BOUNDS["sensing_range"]
        if not (r_min <= self.sensing_range <= r_max):
            raise ValueError(
                f"sensing_range ({self.sensing_range}) must be in [{r_min}, {r_max}] m"
            )

    @property
    def area(self) -> float:
        """Planar cross-sectional area (width * length) in m^2."""
        return self.width * self.length

    @property
    def rotational_inertia(self) -> float:
        """Moment of inertia for a rectangular 2D rigid box: I = (1/12) * m * (w^2 + l^2)."""
        return (1.0 / 12.0) * self.mass * (self.width ** 2 + self.length ** 2)

    def to_dict(self) -> Dict[str, Any]:
        """Converts to a dictionary representation with native Python types."""
        return {
            "width": float(self.width),
            "length": float(self.length),
            "mass": float(self.mass),
            "push_force": float(self.push_force),
            "grippy_faces": [float(x) for x in self.grippy_faces],
            "sensing_range": float(self.sensing_range),
            "area": float(self.area),
            "rotational_inertia": float(self.rotational_inertia),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "BodyDesign":
        """Instantiates BodyDesign from a dictionary."""
        faces = tuple(float(x) for x in data["grippy_faces"])
        return cls(
            width=float(data["width"]),
            length=float(data["length"]),
            mass=float(data["mass"]),
            push_force=float(data["push_force"]),
            grippy_faces=faces,
            sensing_range=float(data["sensing_range"]),
        )

    def to_json(self, indent: int = 2) -> str:
        """Serializes to a canonical JSON string."""
        return json.dumps(self.to_dict(), indent=indent, sort_keys=True)

    @classmethod
    def from_json(cls, json_str: str) -> "BodyDesign":
        """Deserializes from a JSON string."""
        return cls.from_dict(json.loads(json_str))

    @classmethod
    def from_file(cls, path: Union[str, Path]) -> "BodyDesign":
        """Loads BodyDesign from a JSON file."""
        content = Path(path).read_text(encoding="utf-8")
        return cls.from_json(content)

    def to_file(self, path: Union[str, Path]) -> None:
        """Saves BodyDesign to a JSON file."""
        Path(path).write_text(self.to_json(), encoding="utf-8")

    def compute_sha256(self) -> str:
        """Computes a deterministic SHA-256 fingerprint of the morphology.
        
        Used by the evaluator to verify that all creatures in a swarm are
        exact identical clones and that policy evaluations are reproducible.
        """
        canonical_bytes = json.dumps(
            {
                "width": round(self.width, 6),
                "length": round(self.length, 6),
                "mass": round(self.mass, 6),
                "push_force": round(self.push_force, 6),
                "grippy_faces": [round(x, 6) for x in self.grippy_faces],
                "sensing_range": round(self.sensing_range, 6),
            },
            sort_keys=True,
        ).encode("utf-8")
        return hashlib.sha256(canonical_bytes).hexdigest()

    def to_normalized_vector(self) -> List[float]:
        """Returns normalized [0, 1] vector of morphological features for policy inputs."""
        w_min, w_max = BOUNDS["width"]
        l_min, l_max = BOUNDS["length"]
        m_min, m_max = BOUNDS["mass"]
        f_min, f_max = BOUNDS["push_force"]
        mu_min, mu_max = BOUNDS["friction_face"]
        r_min, r_max = BOUNDS["sensing_range"]

        return [
            (self.width - w_min) / (w_max - w_min),
            (self.length - l_min) / (l_max - l_min),
            (self.mass - m_min) / (m_max - m_min),
            (self.push_force - f_min) / (f_max - f_min),
            (self.grippy_faces[0] - mu_min) / (mu_max - mu_min),
            (self.grippy_faces[1] - mu_min) / (mu_max - mu_min),
            (self.grippy_faces[2] - mu_min) / (mu_max - mu_min),
            (self.grippy_faces[3] - mu_min) / (mu_max - mu_min),
            (self.sensing_range - r_min) / (r_max - r_min),
        ]
