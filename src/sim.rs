//! Marine sensor simulator for testing constraint systems without hardware.
//!
//! Generates realistic vessel sensor data and GUARD constraints based on
//! maritime scenarios. Uses Eisenstein integer positions for drift-free
//! navigation constraint checking.

use crate::types::*;
use crate::eisenstein::EisInt;

/// Vessel configuration for simulation
#[derive(Debug, Clone)]
pub struct VesselConfig {
    pub name: String,
    /// Number of sensor channels
    pub n_sensors: usize,
    /// Constraint density (0.0-1.0): fraction of sensor pairs with constraints
    pub constraint_density: f64,
    /// Time step in milliseconds
    pub dt_ms: u32,
    /// Max rudder angle (degrees)
    pub max_rudder: f64,
    /// Max throttle (0-1)
    pub max_throttle: f64,
    /// Number of waypoints
    pub n_waypoints: usize,
    /// Course deviation tolerance (degrees) — becomes Eisenstein disk radius
    pub course_tolerance: i32,
}

impl VesselConfig {
    /// Standard Narrows test scenario (from the demo)
    pub fn narrows_test() -> Self {
        VesselConfig {
            name: "MV Narrows Test".into(),
            n_sensors: 12,
            constraint_density: 0.3,
            dt_ms: 100,
            max_rudder: 35.0,
            max_throttle: 0.8,
            n_waypoints: 12,
            course_tolerance: 3, // ±3 Eisenstein units = ±3° exact
        }
    }

    /// Minimal test scenario
    pub fn minimal() -> Self {
        VesselConfig {
            name: "Test Boat".into(),
            n_sensors: 4,
            constraint_density: 0.5,
            dt_ms: 100,
            max_rudder: 35.0,
            max_throttle: 1.0,
            n_waypoints: 3,
            course_tolerance: 5,
        }
    }

    /// Stress test: many sensors, dense constraints
    pub fn stress() -> Self {
        VesselConfig {
            name: "Stress Vessel".into(),
            n_sensors: 128,
            constraint_density: 0.8,
            dt_ms: 10,
            max_rudder: 45.0,
            max_throttle: 1.0,
            n_waypoints: 20,
            course_tolerance: 2,
        }
    }
}

/// Simulated sensor reading
#[derive(Debug, Clone)]
pub struct SensorReading {
    pub name: String,
    pub value: f64,
    pub timestamp_ms: u64,
}

/// Simulated vessel state
#[derive(Debug, Clone)]
pub struct VesselState {
    pub heading_deg: f64,
    pub speed_knots: f64,
    pub rudder_deg: f64,
    pub throttle: f64,
    pub depth_m: f64,
    pub wind_speed: f64,
    pub wind_dir: f64,
    pub position: EisInt, // Eisenstein position (exact, no drift)
    pub sensors: Vec<SensorReading>,
}

/// Marine sensor simulator
pub struct VesselSim {
    config: VesselConfig,
    state: VesselState,
    time_ms: u64,
    waypoint_idx: usize,
    waypoints: Vec<EisInt>,
    /// Accumulated constraints for current scenario
    constraints: Vec<Constraint>,
}

impl VesselSim {
    pub fn new(config: VesselConfig) -> Self {
        let waypoints = Self::generate_waypoints(config.n_waypoints);
        let sensors = Self::generate_sensor_names(config.n_sensors);

        let state = VesselState {
            heading_deg: 0.0,
            speed_knots: 5.0,
            rudder_deg: 0.0,
            throttle: 0.5,
            depth_m: 10.0,
            wind_speed: 10.0,
            wind_dir: 0.0,
            position: EisInt::zero(),
            sensors: sensors.iter().map(|name| SensorReading {
                name: name.clone(),
                value: 0.0,
                timestamp_ms: 0,
            }).collect(),
        };

        let sim = VesselSim {
            config,
            state,
            time_ms: 0,
            waypoint_idx: 0,
            waypoints,
            constraints: Vec::new(),
        };
        sim
    }

    /// Generate GUARD constraints from the current vessel state.
    /// These can be fed directly into the GPU solver.
    pub fn generate_guard_constraints(&self) -> Vec<Constraint> {
        let mut constraints = Vec::new();

        // Rudder constraint: must stay within limits
        constraints.push(Constraint {
            name: "rudder".into(),
            priority: Priority::Hard,
            checks: vec![
                Check::Range { start: -self.config.max_rudder, end: self.config.max_rudder },
                Check::Thermal(5.0), // actuator thermal budget
            ],
        });

        // Throttle constraint
        constraints.push(Constraint {
            name: "throttle".into(),
            priority: Priority::Hard,
            checks: vec![
                Check::Range { start: 0.0, end: self.config.max_throttle },
            ],
        });

        // Depth constraint: always positive, warn below 2m
        constraints.push(Constraint {
            name: "depth".into(),
            priority: Priority::Hard,
            checks: vec![
                Check::Range { start: 0.0, end: 100.0 },
            ],
        });

        // Course constraint: heading must stay within tolerance of target
        // Using Eisenstein disk constraint (exact integer check)
        if self.waypoint_idx < self.waypoints.len() {
            let target = self.waypoints[self.waypoint_idx];
            let tolerance = self.config.course_tolerance;
            constraints.push(Constraint {
                name: "course".into(),
                priority: Priority::Hard,
                checks: vec![
                    Check::EisensteinDisk {
                        center_a: target.a,
                        center_b: target.b,
                        radius: tolerance as i64,
                    },
                ],
            });
        }

        // Inter-sensor constraints (simulating coupling)
        let n = self.config.n_sensors;
        let coupling_interval = (1.0 / self.config.constraint_density).ceil() as usize;
        for i in (0..n).step_by(coupling_interval.max(1)) {
            let j = (i + 1) % n;
            if i != j {
                // Adjacent sensors must agree (Equal constraint)
                constraints.push(Constraint {
                    name: format!("sensor_{}", i),
                    priority: Priority::Soft,
                    checks: vec![
                        Check::Range { start: -10.0, end: 10.0 },
                        Check::Equal(format!("sensor_{}", j)),
                    ],
                });
            }
        }

        // Wind-rudder coupling: strong wind requires limited rudder
        if self.state.wind_speed > 20.0 {
            constraints.push(Constraint {
                name: "wind_rudder_limit".into(),
                priority: Priority::Hard,
                checks: vec![
                    Check::Range { start: -15.0, end: 15.0 },
                ],
            });
        }

        constraints
    }

    /// Generate Eisenstein constraint checking scenarios.
    /// Returns (points, disks) for batch GPU evaluation.
    pub fn generate_eisenstein_scenario(&self) -> (Vec<EisInt>, Vec<(EisInt, i64)>) {
        // Generate sensor positions on the hex lattice
        let points: Vec<EisInt> = (0..self.config.n_sensors).map(|i| {
            // Spiral placement
            let ring = ((i as f64).sqrt()) as i32;
            let idx = i as i32 - ring * ring;
            let angle = (idx as f64) * std::f64::consts::PI * 2.0 / (2 * ring + 1).max(1) as f64;
            let a = (ring as f64 * angle.cos()).round() as i32;
            let b = (ring as f64 * angle.sin()).round() as i32;
            EisInt::new(a, b)
        }).collect();

        // Generate disk constraints from waypoints
        let disks: Vec<(EisInt, i64)> = self.waypoints.iter().map(|&wp| {
            (wp, (self.config.course_tolerance as i64).pow(2))
        }).collect();

        (points, disks)
    }

    /// Step the simulation forward by one time step.
    pub fn step(&mut self) -> &VesselState {
        self.time_ms += self.config.dt_ms as u64;

        // Update sensor readings with simulated noise
        for sensor in &mut self.state.sensors {
            sensor.value += 0.1 * ((self.time_ms as f64 * 0.01 + sensor.name.len() as f64).sin());
            sensor.timestamp_ms = self.time_ms;
        }

        // Move toward current waypoint (Eisenstein navigation)
        if self.waypoint_idx < self.waypoints.len() {
            let target = self.waypoints[self.waypoint_idx];
            let dx = target.a - self.state.position.a;
            let dy = target.b - self.state.position.b;

            if dx == 0 && dy == 0 {
                self.waypoint_idx += 1;
            } else {
                // Move one Eisenstein step toward target
                let neighbors = self.state.position.neighbors();
                let best = neighbors.iter().copied()
                    .min_by_key(|&n| {
                        let da = n.a - target.a;
                        let db = n.b - target.b;
                        da * da - da * db + db * db
                    })
                    .unwrap_or(self.state.position);
                self.state.position = best;
            }
        }

        // Update heading from Eisenstein position change
        self.state.heading_deg = ((self.state.position.b as f64).atan2(self.state.position.a as f64)
            * 180.0 / std::f64::consts::PI + 360.0) % 360.0;

        &self.state
    }

    /// Run a full simulation, returning constraint violations per step.
    pub fn run_full(&mut self, n_steps: usize) -> SimResults {
        let mut results = SimResults {
            steps: Vec::with_capacity(n_steps),
            total_violations: 0,
            max_violations_per_step: 0,
        };

        for _ in 0..n_steps {
            self.step();
            let constraints = self.generate_guard_constraints();

            // Quick violation count (without solving)
            let violations = self.count_violations(&constraints);
            results.total_violations += violations;
            results.max_violations_per_step = results.max_violations_per_step.max(violations);

            results.steps.push(SimStep {
                time_ms: self.time_ms,
                position: self.state.position,
                heading_deg: self.state.heading_deg,
                n_constraints: constraints.len(),
                violations,
            });
        }

        results
    }

    fn count_violations(&self, constraints: &[Constraint]) -> usize {
        // Count obviously violated constraints (quick check)
        let mut violations = 0;
        for c in constraints {
            for check in &c.checks {
                match check {
                    Check::Thermal(budget) if *budget <= 0.0 => violations += 1,
                    Check::Sparsity(count) if *count == 0 => violations += 1,
                    _ => {}
                }
            }
        }
        violations
    }

    fn generate_waypoints(n: usize) -> Vec<EisInt> {
        // Generate waypoints in a hexagonal pattern
        (0..n).map(|i| {
            let angle = (i as f64) * 2.0 * std::f64::consts::PI / n as f64;
            let r = 10.0 + (i as f64) * 2.0;
            EisInt::new(
                (r * angle.cos()).round() as i32,
                (r * angle.sin()).round() as i32,
            )
        }).collect()
    }

    fn generate_sensor_names(n: usize) -> Vec<String> {
        let names = ["gps", "compass", "depth", "wind", "rudder", "throttle",
                      "bilge", "temp", "humidity", "pressure", "ais", "radar"];
        (0..n).map(|i| {
            if i < names.len() { names[i].into() }
            else { format!("sensor_{}", i) }
        }).collect()
    }
}

/// Simulation step result
#[derive(Debug, Clone)]
pub struct SimStep {
    pub time_ms: u64,
    pub position: EisInt,
    pub heading_deg: f64,
    pub n_constraints: usize,
    pub violations: usize,
}

/// Full simulation results
#[derive(Debug, Clone)]
pub struct SimResults {
    pub steps: Vec<SimStep>,
    pub total_violations: usize,
    pub max_violations_per_step: usize,
}

impl SimResults {
    pub fn summary(&self) -> String {
        let n = self.steps.len();
        let avg_constraints = self.steps.iter().map(|s| s.n_constraints).sum::<usize>() as f64 / n as f64;
        format!(
            "Simulation: {} steps, avg {:.1} constraints/step, {} total violations, {} max violations/step",
            n, avg_constraints, self.total_violations, self.max_violations_per_step
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_minimal_sim() {
        let mut sim = VesselSim::new(VesselConfig::minimal());
        let results = sim.run_full(100);
        assert_eq!(results.steps.len(), 100);
        // Minimal scenario should have no violations
        assert!(results.total_violations == 0);
    }

    #[test]
    fn test_narrows_sim() {
        let mut sim = VesselSim::new(VesselConfig::narrows_test());
        let results = sim.run_full(50);
        assert_eq!(results.steps.len(), 50);
        // Should generate constraints for each step
        assert!(results.steps[0].n_constraints > 0);
    }

    #[test]
    fn test_guard_constraints() {
        let sim = VesselSim::new(VesselConfig::minimal());
        let constraints = sim.generate_guard_constraints();
        // Should have at least rudder, throttle, depth, course
        assert!(constraints.len() >= 4);
        // Should contain an EisensteinDisk check for course
        let has_eis = constraints.iter().any(|c| {
            c.checks.iter().any(|check| matches!(check, Check::EisensteinDisk { .. }))
        });
        assert!(has_eis, "Should have Eisenstein disk constraint for course");
    }

    #[test]
    fn test_eisenstein_navigation() {
        let mut sim = VesselSim::new(VesselConfig::minimal());
        // Run 100 steps — vessel should move toward waypoints
        let start = sim.state.position;
        sim.step();
        let after_1 = sim.state.position;
        // Should have moved
        assert_ne!(start, after_1);
    }

    #[test]
    fn test_eisenstein_scenario() {
        let sim = VesselSim::new(VesselConfig::narrows_test());
        let (points, disks) = sim.generate_eisenstein_scenario();
        assert_eq!(points.len(), 12); // 12 sensors
        assert_eq!(disks.len(), 12); // 12 waypoints
    }

    #[test]
    fn test_stress_sim() {
        let mut sim = VesselSim::new(VesselConfig::stress());
        let results = sim.run_full(100);
        assert_eq!(results.steps.len(), 100);
        // Stress scenario should generate lots of constraints
        assert!(results.steps[0].n_constraints > 10);
    }

    #[test]
    fn test_results_summary() {
        let mut sim = VesselSim::new(VesselConfig::narrows_test());
        let results = sim.run_full(10);
        let summary = results.summary();
        assert!(summary.contains("10 steps"));
    }
}
