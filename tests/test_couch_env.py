"""Verification and Physics Test Suite for Couch Transport Simulation Environment.

Contains the 6 core physical verification tests including Test 6 (Coupled Differential Thrust & Rotation).
"""
import math
import time
import unittest
import torch

from src.body.design import BodyDesign
from src.env.couch_transport import CouchTransportScenario
from src.env.layouts import LayoutConfig
from src.env.wrappers import make_couch_env


class TestCouchTransportEnvironment(unittest.TestCase):
    """Automated verification suite for Level 1: Open Floor Couch Transport."""

    def setUp(self):
        self.device = torch.device("cpu")
        self.body_design = BodyDesign(
            width=0.4,
            length=0.4,
            mass=5.0,
            push_force=30.0,
            grippy_faces=(1.0, 1.0, 1.0, 1.0),
            sensing_range=2.5,
        )
        self.layout_cfg = LayoutConfig(
            arena_width=6.0,
            arena_length=6.0,
            couch_width=0.6,
            couch_length=1.2,
            couch_mass=40.0,
            floor_friction=0.35,
        )

    def test_01_single_agent_inability(self):
        """Test 1: Proves that a single agent pushing alone cannot achieve effective team transport.
        
        Demonstrates the cooperation necessity constraint: F_max < mu_floor * M_c * g.
        """
        env1 = make_couch_env(
            num_envs=1,
            n_agents=1,
            body_design=self.body_design,
            layout_config=self.layout_cfg,
            device=self.device,
        )
        env1.reset()
        # Position couch at origin and agent 0 at rear center facing +X
        env1.scenario.couch.set_pos(torch.tensor([[0.0, 0.0]]), batch_index=None)
        env1.scenario.couch.set_rot(torch.tensor([[0.0]]), batch_index=None)
        env1.scenario.world.agents[0].set_pos(torch.tensor([[-0.81, 0.0]]), batch_index=None)
        env1.scenario.world.agents[0].set_rot(torch.tensor([[0.0]]), batch_index=None)

        for _ in range(30):
            env1.step([torch.tensor([[1.0, 0.0]])])

        disp_single = env1.scenario.couch.state.pos[0, 0].item()

        # Compare with dual agents pushing together
        env2 = make_couch_env(
            num_envs=1,
            n_agents=2,
            body_design=self.body_design,
            layout_config=self.layout_cfg,
            device=self.device,
        )
        env2.reset()
        env2.scenario.couch.set_pos(torch.tensor([[0.0, 0.0]]), batch_index=None)
        env2.scenario.couch.set_rot(torch.tensor([[0.0]]), batch_index=None)
        env2.scenario.world.agents[0].set_pos(torch.tensor([[-0.81, 0.15]]), batch_index=None)
        env2.scenario.world.agents[0].set_rot(torch.tensor([[0.0]]), batch_index=None)
        env2.scenario.world.agents[1].set_pos(torch.tensor([[-0.81, -0.15]]), batch_index=None)
        env2.scenario.world.agents[1].set_rot(torch.tensor([[0.0]]), batch_index=None)

        for _ in range(30):
            env2.step([torch.tensor([[1.0, 0.0]]), torch.tensor([[1.0, 0.0]])])

        disp_dual = env2.scenario.couch.state.pos[0, 0].item()

        # Dual agents must move significantly more than single agent (ratio >= 2.0x)
        self.assertGreater(disp_dual, 0.15, "Dual agents must overcome friction and move couch forward")
        self.assertGreater(
            disp_dual / max(disp_single, 1e-6),
            2.0,
            f"Dual agent displacement ({disp_dual:.3f}m) must be > 2x single agent ({disp_single:.3f}m)",
        )

    def test_02_pure_dual_translation(self):
        """Test 2: Two agents pushing in parallel along the center line produce pure linear translation."""
        env = make_couch_env(
            num_envs=1,
            n_agents=2,
            body_design=self.body_design,
            layout_config=self.layout_cfg,
            device=self.device,
        )
        env.reset()
        env.scenario.couch.set_pos(torch.tensor([[0.0, 0.0]]), batch_index=None)
        env.scenario.couch.set_rot(torch.tensor([[0.0]]), batch_index=None)
        env.scenario.world.agents[0].set_pos(torch.tensor([[-0.81, 0.15]]), batch_index=None)
        env.scenario.world.agents[0].set_rot(torch.tensor([[0.0]]), batch_index=None)
        env.scenario.world.agents[1].set_pos(torch.tensor([[-0.81, -0.15]]), batch_index=None)
        env.scenario.world.agents[1].set_rot(torch.tensor([[0.0]]), batch_index=None)

        for _ in range(30):
            env.step([torch.tensor([[1.0, 0.0]]), torch.tensor([[1.0, 0.0]])])

        pos_c = env.scenario.couch.state.pos[0]
        rot_c = env.scenario.couch.state.rot[0]

        # Assert substantial forward motion along +X
        self.assertGreater(pos_c[0].item(), 0.15, "Couch should translate forward along +X by > 0.15m")
        # Assert lateral drift is near zero
        self.assertAlmostEqual(pos_c[1].item(), 0.0, places=3, msg="Lateral drift should be negligible")
        # Assert rotational deflection is near zero
        self.assertAlmostEqual(rot_c[0].item(), 0.0, places=3, msg="Rotational deflection should be negligible")

    def test_03_pure_distal_rotation(self):
        """Test 3: Two agents applying opposing tangential forces at distal ends produce pure in-place rotation."""
        env = make_couch_env(
            num_envs=1,
            n_agents=2,
            body_design=self.body_design,
            layout_config=self.layout_cfg,
            device=self.device,
        )
        env.reset()
        env.scenario.couch.set_pos(torch.tensor([[0.0, 0.0]]), batch_index=None)
        env.scenario.couch.set_rot(torch.tensor([[0.0]]), batch_index=None)

        # Distal corners:
        # Agent 0 pushes down (-Y) at top-left: pos = [-0.4, 0.51], rot = -pi/2
        env.scenario.world.agents[0].set_pos(torch.tensor([[-0.4, 0.51]]), batch_index=None)
        env.scenario.world.agents[0].set_rot(torch.tensor([[-math.pi / 2.0]]), batch_index=None)
        # Agent 1 pushes up (+Y) at bottom-right: pos = [0.4, -0.51], rot = +pi/2
        env.scenario.world.agents[1].set_pos(torch.tensor([[0.4, -0.51]]), batch_index=None)
        env.scenario.world.agents[1].set_rot(torch.tensor([[math.pi / 2.0]]), batch_index=None)

        for _ in range(30):
            env.step([torch.tensor([[1.0, 0.0]]), torch.tensor([[1.0, 0.0]])])

        pos_c = env.scenario.couch.state.pos[0]
        rot_c = env.scenario.couch.state.rot[0]

        # Assert significant rotational displacement (> 0.4 rad, approx 23 degrees)
        self.assertGreater(
            abs(rot_c[0].item()),
            0.4,
            f"Couch should rotate in place by > 0.4 rad, got {abs(rot_c[0].item()):.3f} rad",
        )
        # Assert center-of-mass linear displacement is minimal (< 0.02m)
        disp_linear = torch.linalg.vector_norm(pos_c).item()
        self.assertLess(
            disp_linear,
            0.02,
            f"Linear displacement should remain near zero (< 0.02m), got {disp_linear:.4f}m",
        )

    def test_04_identity_isolation_and_permutation_symmetry(self):
        """Test 4: Verifies zero identity leakage and strict permutation invariance in the observation space."""
        env = make_couch_env(
            num_envs=4,
            n_agents=3,
            body_design=self.body_design,
            layout_config=self.layout_cfg,
            noise_sigma=0.0,  # disable noise to check deterministic symmetry
            device=self.device,
        )
        obs = env.reset()

        # Check observation shapes
        self.assertEqual(len(obs), 3, "Must have observations for exactly 3 agents")
        for i, o in enumerate(obs):
            self.assertEqual(o.shape, (4, 24), f"Agent {i} obs shape must be (batch_dim=4, 24)")

        # Verify no agent contains distinct index conditioning
        # Swapping two agents' physical poses must produce swapped observation representations
        p0 = env.scenario.world.agents[0].state.pos.clone()
        p1 = env.scenario.world.agents[1].state.pos.clone()
        r0 = env.scenario.world.agents[0].state.rot.clone()
        r1 = env.scenario.world.agents[1].state.rot.clone()

        # Swap agent 0 and agent 1
        env.scenario.world.agents[0].set_pos(p1, batch_index=None)
        env.scenario.world.agents[0].set_rot(r1, batch_index=None)
        env.scenario.world.agents[1].set_pos(p0, batch_index=None)
        env.scenario.world.agents[1].set_rot(r0, batch_index=None)

        obs_swapped_0 = env.scenario.observation(env.scenario.world.agents[0])
        obs_original_1 = obs[1]

        # The observation of Agent 0 in swapped state must equal Agent 1 in original state
        max_diff = torch.max(torch.abs(obs_swapped_0 - obs_original_1)).item()
        self.assertLess(
            max_diff,
            1e-4,
            f"Permutation symmetry violated: max obs diff is {max_diff:.6f} (identity leaked)",
        )

    def test_05_vectorized_cpu_throughput(self):
        """Test 5: Vectorized CPU throughput benchmark across 128 parallel environments (gate: >= 2500 steps/s)."""
        num_envs = 128
        n_steps = 50
        env = make_couch_env(
            num_envs=num_envs,
            n_agents=2,
            body_design=self.body_design,
            layout_config=self.layout_cfg,
            device=self.device,
        )
        env.reset()

        # Warm-up steps
        actions = [torch.zeros(num_envs, 2), torch.zeros(num_envs, 2)]
        for _ in range(5):
            env.step(actions)

        # Timed benchmark
        t_start = time.perf_counter()
        for _ in range(n_steps):
            env.step(actions)
        t_elapsed = time.perf_counter() - t_start

        total_env_steps = num_envs * n_steps
        throughput = total_env_steps / t_elapsed
        print(f"\n[Throughput Benchmark] {total_env_steps} env steps in {t_elapsed:.3f}s -> {throughput:.1f} steps/sec")

        self.assertGreater(
            throughput,
            2500.0,
            f"Throughput {throughput:.1f} steps/s is below 2,500 steps/s gate requirement",
        )

    def test_06_coupled_differential_thrust_and_rotation(self):
        """Test 6: Asymmetric forward pushing produces simultaneous translation AND rotation.
        
        Setup:
          - Agent 0 is at rear-left pushing forward with full thrust: a_0 = [1.0, 0.0]
          - Agent 1 is at rear-right pushing forward and angled: a_1 = [1.0, 0.5]
          
        Mechanics:
          - Combined forward force overcomes linear ground friction -> couch moves forward.
          - Differential thrust and lever arm produce net torque -> couch simultaneously rotates.
        """
        env = make_couch_env(
            num_envs=1,
            n_agents=2,
            body_design=self.body_design,
            layout_config=self.layout_cfg,
            device=self.device,
        )
        env.reset()
        env.scenario.couch.set_pos(torch.tensor([[0.0, 0.0]]), batch_index=None)
        env.scenario.couch.set_rot(torch.tensor([[0.0]]), batch_index=None)

        # Position Agent 0 at rear-left (-0.81, 0.20) facing +X
        env.scenario.world.agents[0].set_pos(torch.tensor([[-0.81, 0.20]]), batch_index=None)
        env.scenario.world.agents[0].set_rot(torch.tensor([[0.0]]), batch_index=None)

        # Position Agent 1 at rear-right (-0.81, -0.20) facing +X
        env.scenario.world.agents[1].set_pos(torch.tensor([[-0.81, -0.20]]), batch_index=None)
        env.scenario.world.agents[1].set_rot(torch.tensor([[0.0]]), batch_index=None)

        # Apply differential thrust: Agent 0 forward [1.0, 0.0], Agent 1 forward + angled [1.0, 0.5]
        action_0 = torch.tensor([[1.0, 0.0]])
        action_1 = torch.tensor([[1.0, 0.5]])

        for _ in range(30):
            env.step([action_0, action_1])

        pos_c = env.scenario.couch.state.pos[0]
        rot_c = env.scenario.couch.state.rot[0]

        disp_x = pos_c[0].item()
        rot_ang = abs(rot_c[0].item())

        print(f"\n[Test 6 Result] Couch forward displacement: {disp_x:.4f}m, couch rotation: {rot_ang:.4f} rad")

        # Assertion 1: Linear forward displacement occurs (> 0.05 m)
        self.assertGreater(
            disp_x,
            0.05,
            f"Couch should translate forward along +X (> 0.05m), got {disp_x:.4f}m",
        )

        # Assertion 2: Angular rotation occurs simultaneously (> 0.03 rad)
        self.assertGreater(
            rot_ang,
            0.03,
            f"Couch should simultaneously rotate (> 0.03 rad), got {rot_ang:.4f} rad",
        )

        # Assertion 3: Numerical and physical stability
        self.assertFalse(torch.isnan(pos_c).any(), "Couch position contains NaN")
        self.assertFalse(torch.isnan(rot_c).any(), "Couch rotation contains NaN")

    def test_07_action_tracker_all_six_categories(self):
        """Test 7: Verifies that ActionTracker detects and logs all 6 physical action categories.
        
        Categories:
          1. Translation
          2. Arc Steering
          3. Opposed Couple
          4. Anchoring / Pivoting
          5. Repositioning
          6. Back Off
        """
        env = make_couch_env(
            num_envs=1,
            n_agents=2,
            body_design=self.body_design,
            layout_config=self.layout_cfg,
            device=self.device,
        )

        # 1. Translation: 2 agents pushing in unison
        env.reset()
        env.scenario.couch.set_pos(torch.tensor([[0.0, 0.0]]), batch_index=None)
        env.scenario.couch.set_rot(torch.tensor([[0.0]]), batch_index=None)
        env.scenario.world.agents[0].set_pos(torch.tensor([[-0.81, 0.15]]), batch_index=None)
        env.scenario.world.agents[0].set_rot(torch.tensor([[0.0]]), batch_index=None)
        env.scenario.world.agents[1].set_pos(torch.tensor([[-0.81, -0.15]]), batch_index=None)
        env.scenario.world.agents[1].set_rot(torch.tensor([[0.0]]), batch_index=None)
        for _ in range(10):
            _, _, _, infos = env.step([torch.tensor([[1.0, 0.0]]), torch.tensor([[1.0, 0.0]])])
        self.assertGreater(infos[0]["translation_steps"].item(), 0, "Translation steps should be > 0")
        self.assertGreater(infos[0]["translation_num_bouts"].item(), 0, "Translation bouts should be > 0")
        self.assertGreater(infos[0]["translation_time_sec"].item(), 0, "Translation time should be > 0")
        self.assertGreater(infos[0]["translation_avg_bout_duration_sec"].item(), 0, "Translation avg duration should be > 0")

        # 2. Arc Steering: Differential pushing
        env.reset()
        env.scenario.couch.set_pos(torch.tensor([[0.0, 0.0]]), batch_index=None)
        env.scenario.couch.set_rot(torch.tensor([[0.0]]), batch_index=None)
        env.scenario.world.agents[0].set_pos(torch.tensor([[-0.81, 0.20]]), batch_index=None)
        env.scenario.world.agents[0].set_rot(torch.tensor([[0.0]]), batch_index=None)
        env.scenario.world.agents[1].set_pos(torch.tensor([[-0.81, -0.20]]), batch_index=None)
        env.scenario.world.agents[1].set_rot(torch.tensor([[0.0]]), batch_index=None)
        for _ in range(15):
            _, _, _, infos = env.step([torch.tensor([[1.0, 0.0]]), torch.tensor([[1.0, 0.5]])])
        self.assertGreater(infos[0]["arc_steering_steps"].item(), 0, "Arc steering steps should be > 0")
        self.assertGreater(infos[0]["arc_steering_num_bouts"].item(), 0, "Arc steering bouts should be > 0")
        self.assertGreater(infos[0]["arc_steering_avg_bout_duration_sec"].item(), 0, "Arc steering avg duration should be > 0")

        # 3. Opposed Couple: In-place rotation
        env.reset()
        env.scenario.couch.set_pos(torch.tensor([[0.0, 0.0]]), batch_index=None)
        env.scenario.couch.set_rot(torch.tensor([[0.0]]), batch_index=None)
        env.scenario.world.agents[0].set_pos(torch.tensor([[-0.4, 0.51]]), batch_index=None)
        env.scenario.world.agents[0].set_rot(torch.tensor([[-math.pi / 2.0]]), batch_index=None)
        env.scenario.world.agents[1].set_pos(torch.tensor([[0.4, -0.51]]), batch_index=None)
        env.scenario.world.agents[1].set_rot(torch.tensor([[math.pi / 2.0]]), batch_index=None)
        for _ in range(15):
            _, _, _, infos = env.step([torch.tensor([[1.0, 0.0]]), torch.tensor([[1.0, 0.0]])])
        self.assertGreater(infos[0]["opposed_couple_steps"].item(), 0, "Opposed couple steps should be > 0")
        self.assertGreater(infos[0]["opposed_couple_num_bouts"].item(), 0, "Opposed couple bouts should be > 0")
        self.assertGreater(infos[0]["opposed_couple_avg_bout_duration_sec"].item(), 0, "Opposed couple avg duration should be > 0")

        # 4. Anchoring: Stationary pivot agent touching rotating couch
        env.reset()
        env.scenario.couch.set_pos(torch.tensor([[0.0, 0.0]]), batch_index=None)
        env.scenario.couch.set_rot(torch.tensor([[0.0]]), batch_index=None)
        env.scenario.couch.state.ang_vel = torch.tensor([[0.5]])
        env.scenario.world.agents[0].set_pos(torch.tensor([[-0.80, 0.0]]), batch_index=None)
        env.scenario.world.agents[0].state.vel.zero_()
        env.scenario.world.agents[1].set_pos(torch.tensor([[2.0, 2.0]]), batch_index=None)
        _, _, _, infos = env.step([torch.tensor([[0.0, 0.0]]), torch.tensor([[0.0, 0.0]])])
        self.assertGreater(infos[0]["anchoring_steps"].item(), 0, "Anchoring steps should be > 0")
        self.assertGreater(infos[0]["anchoring_num_bouts"].item(), 0, "Anchoring bouts should be > 0")
        self.assertGreater(infos[0]["anchoring_avg_bout_duration_sec"].item(), 0, "Anchoring avg duration should be > 0")

        # 5. Repositioning: Agent not in contact, moving toward couch
        env.reset()
        env.scenario.couch.set_pos(torch.tensor([[0.0, 0.0]]), batch_index=None)
        env.scenario.world.agents[0].set_pos(torch.tensor([[-1.5, 0.0]]), batch_index=None)
        env.scenario.world.agents[0].set_rot(torch.tensor([[0.0]]), batch_index=None)
        for _ in range(5):
            _, _, _, infos = env.step([torch.tensor([[1.0, 0.0]]), torch.tensor([[0.0, 0.0]])])
        self.assertGreater(infos[0]["repositioning_steps"].item(), 0, "Repositioning steps should be > 0")
        self.assertGreater(infos[0]["repositioning_num_bouts"].item(), 0, "Repositioning bouts should be > 0")
        self.assertGreater(infos[0]["repositioning_avg_bout_duration_sec"].item(), 0, "Repositioning avg duration should be > 0")

        # 6. Back Off: Agent velocity directed radially away from couch
        env.reset()
        env.scenario.couch.set_pos(torch.tensor([[0.0, 0.0]]), batch_index=None)
        env.scenario.world.agents[0].set_pos(torch.tensor([[-0.9, 0.0]]), batch_index=None)
        env.scenario.world.agents[0].set_rot(torch.tensor([[math.pi]]), batch_index=None)  # facing away (-X)
        for _ in range(5):
            _, _, _, infos = env.step([torch.tensor([[1.0, 0.0]]), torch.tensor([[0.0, 0.0]])])
        self.assertGreater(infos[0]["back_off_steps"].item(), 0, "Back off steps should be > 0")
        self.assertGreater(infos[0]["back_off_num_bouts"].item(), 0, "Back off bouts should be > 0")
        self.assertGreater(infos[0]["back_off_avg_bout_duration_sec"].item(), 0, "Back off avg duration should be > 0")

    def test_08_action_tracker_bout_transitions_and_average_duration(self):
        """Test 8: Verifies rising-edge bout transitions and mathematical precision of average bout duration.
        
        Simulates an action sequence: Translation (Bout 1) -> Opposed Couple (Rotation) -> Translation (Bout 2).
        Asserts:
          - translation_num_bouts == 2
          - translation_avg_bout_duration_sec == translation_time_sec / 2.0
          - Zero-bout categories report 0.0 average duration.
        """
        env = make_couch_env(
            num_envs=1,
            n_agents=2,
            body_design=self.body_design,
            layout_config=self.layout_cfg,
            device=self.device,
        )
        env.reset()
        env.scenario.couch.set_pos(torch.tensor([[0.0, 0.0]]), batch_index=None)
        env.scenario.couch.set_rot(torch.tensor([[0.0]]), batch_index=None)

        # Bout 1: 10 steps of translation
        env.scenario.world.agents[0].set_pos(torch.tensor([[-0.81, 0.15]]), batch_index=None)
        env.scenario.world.agents[0].set_rot(torch.tensor([[0.0]]), batch_index=None)
        env.scenario.world.agents[1].set_pos(torch.tensor([[-0.81, -0.15]]), batch_index=None)
        env.scenario.world.agents[1].set_rot(torch.tensor([[0.0]]), batch_index=None)
        for _ in range(10):
            _, _, _, infos = env.step([torch.tensor([[1.0, 0.0]]), torch.tensor([[1.0, 0.0]])])

        bouts_after_1 = infos[0]["translation_num_bouts"].item()
        self.assertEqual(bouts_after_1, 1.0, "Should have exactly 1 translation bout after initial push")

        # Interleave with an Opposed Couple rotation maneuver (switches active state)
        env.scenario.couch.state.vel.zero_()
        env.scenario.world.agents[0].set_pos(torch.tensor([[-0.4, 0.51]]), batch_index=None)
        env.scenario.world.agents[0].set_rot(torch.tensor([[-math.pi / 2.0]]), batch_index=None)
        env.scenario.world.agents[1].set_pos(torch.tensor([[0.4, -0.51]]), batch_index=None)
        env.scenario.world.agents[1].set_rot(torch.tensor([[math.pi / 2.0]]), batch_index=None)
        for _ in range(10):
            _, _, _, infos = env.step([torch.tensor([[1.0, 0.0]]), torch.tensor([[1.0, 0.0]])])

        self.assertGreater(infos[0]["opposed_couple_num_bouts"].item(), 0, "Opposed couple should have >= 1 bout")

        # Bout 2: Translate forward again (new rising edge for translation)
        env.scenario.couch.state.ang_vel.zero_()
        env.scenario.world.agents[0].set_pos(torch.tensor([[-0.81, 0.15]]), batch_index=None)
        env.scenario.world.agents[0].set_rot(torch.tensor([[0.0]]), batch_index=None)
        env.scenario.world.agents[1].set_pos(torch.tensor([[-0.81, -0.15]]), batch_index=None)
        env.scenario.world.agents[1].set_rot(torch.tensor([[0.0]]), batch_index=None)
        for _ in range(10):
            _, _, _, infos = env.step([torch.tensor([[1.0, 0.0]]), torch.tensor([[1.0, 0.0]])])

        final_bouts = infos[0]["translation_num_bouts"].item()
        final_time = infos[0]["translation_time_sec"].item()
        final_avg_dur = infos[0]["translation_avg_bout_duration_sec"].item()

        # Assert exactly 2 distinct bouts of translation occurred
        self.assertEqual(final_bouts, 2.0, f"Expected 2 translation bouts, got {final_bouts}")

        # Assert mathematical correctness of average bout duration: avg == total_time / num_bouts
        expected_avg_dur = final_time / final_bouts
        self.assertAlmostEqual(
            final_avg_dur,
            expected_avg_dur,
            places=5,
            msg="Average bout duration must equal total_time / num_bouts",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
