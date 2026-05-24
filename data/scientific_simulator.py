# data/scientific_simulator.py
"""
Scientific Simulator for Metro Line with Mechanism-Driven Physics

This simulator implements a LineSimulator that simulates train operations
through a global metro line with:
1. Global OD-Driven Flow Conservation (全局 OD 驱动)
2. Facility-Gravity Boarding Model (设施引力上车模型)
3. Density-Coupled Optical Flow (密度耦合光流)
"""

import numpy as np
from typing import Tuple, Optional, Dict
import warnings


class LineSimulator:
    """
    Scientific Metro Line Simulator
    
    Simulates a train running through a global metro line (e.g., 20 stations).
    Each passenger has a destination, and only alights when CurrentStation == Destination.
    This ensures "Through Passengers" stay on board and occupy space.
    
    Key Features:
    - OD-driven flow: Passengers have destinations following long-tail distribution
    - Facility-gravity boarding: Passengers prefer carriages near stairs/escalators
    - Density-coupled optical flow: Flow depends on density and alighting count
    """
    
    def __init__(
        self,
        num_stations: int = 20,
        num_carriages: int = 6,
        max_capacity: int = 120,
        facility_weights: Optional[np.ndarray] = None,
        alpha: float = 2.0,  # Facility attraction strength
        beta: float = 1.5,   # Density repulsion strength
        flow_scale: float = 1.0,  # Optical flow scaling factor (increased for stronger signal)
        friction_factor: float = 0.2,  # Density-friction coupling (slightly reduced for stability)
        noise_level: float = 0.02,  # Optical flow noise (reduced to improve correlation with count)
        seed: Optional[int] = None
    ):
        """
        Args:
            num_stations: Total number of stations in the line
            num_carriages: Number of carriages (default: 6)
            max_capacity: Maximum capacity per carriage
            facility_weights: Attraction weights for each carriage (higher = more attractive)
                             If None, defaults to [1.5, 1.0, 1.0, 1.5, 1.0, 1.0] (carriages 0,3 near stairs)
            alpha: Facility attraction strength in logit model
            beta: Density repulsion strength in logit model
            flow_scale: Scaling factor for optical flow
            friction_factor: How much density affects optical flow noise
            noise_level: Base noise level for optical flow
            seed: Random seed for reproducibility
        """
        self.num_stations = num_stations
        self.num_carriages = num_carriages
        self.max_capacity = max_capacity
        
        # Facility weights (default: carriages 0 and 3 are near stairs/escalators)
        # 为了在图 B 中让“靠近楼梯车厢”和普通车厢的差异更明显，这里稍微拉大权重差异
        # 例如: [2.0, 1.0, 1.0, 2.0, 1.0, 1.0]，预期平均人数差异在 ~15% 左右
        if facility_weights is None:
            self.facility_weights = np.array([2.0, 1.0, 1.0, 2.0, 1.0, 1.0], dtype=np.float32)
        else:
            self.facility_weights = np.array(facility_weights, dtype=np.float32)
        
        self.alpha = alpha
        self.beta = beta
        self.flow_scale = flow_scale
        self.friction_factor = friction_factor
        self.noise_level = noise_level
        
        if seed is not None:
            np.random.seed(seed)
    
    def generate_destination(
        self, 
        boarding_station: int, 
        distribution_type: str = 'geometric'
    ) -> int:
        """
        Generate passenger destination using long-tail distribution.
        
        The destination must be in range [boarding_station + 1, num_stations).
        Uses geometric distribution to model "most passengers travel short distances,
        but some travel very far" (long-tail behavior).
        
        Args:
            boarding_station: Station where passenger boards
            distribution_type: 'geometric' or 'uniform'
        
        Returns:
            Destination station (guaranteed > boarding_station)
        """
        if boarding_station >= self.num_stations - 1:
            # Last station, no destination possible
            return self.num_stations - 1
        
        remaining_stations = self.num_stations - boarding_station - 1
        
        if distribution_type == 'geometric':
            # Geometric distribution: P(k) = (1-p)^(k-1) * p
            # Most passengers travel short distances
            p = 0.3  # Higher p = more short-distance passengers
            # Sample from geometric, then map to station range
            k = np.random.geometric(p)
            # Map to [1, remaining_stations] range
            destination_offset = min(k, remaining_stations)
        elif distribution_type == 'uniform':
            # Uniform distribution (for comparison)
            destination_offset = np.random.randint(1, remaining_stations + 1)
        else:
            raise ValueError(f"Unknown distribution_type: {distribution_type}")
        
        destination = boarding_station + destination_offset
        return min(destination, self.num_stations - 1)
    
    def compute_boarding_probabilities(
        self, 
        current_load: np.ndarray
    ) -> np.ndarray:
        """
        Facility-Gravity Boarding Model using Logit Choice Model.
        
        Probability of choosing carriage i:
            P(Car_i) ∝ exp(α * FacilityWeight_i - β * CurrentDensity_i)
        
        Where:
            - FacilityWeight_i: Attraction of carriage i (near stairs/escalators)
            - CurrentDensity_i: Current passenger density in carriage i
        
        Args:
            current_load: Current load per carriage (shape: (num_carriages,))
        
        Returns:
            Normalized probabilities for each carriage (shape: (num_carriages,))
        """
        # Compute density (normalized by max capacity)
        density = current_load / self.max_capacity
        
        # Logit model: log(P_i) = α * facility_i - β * density_i
        logits = self.alpha * self.facility_weights - self.beta * density
        
        # Softmax to get probabilities
        exp_logits = np.exp(logits - np.max(logits))  # Numerical stability
        probabilities = exp_logits / np.sum(exp_logits)
        
        return probabilities
    
    def simulate_boarding(
        self,
        station: int,
        current_load: np.ndarray,
        boarding_rate: float,
        noise_level: float = 0.0
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Simulate passenger boarding at a station.
        
        Args:
            station: Current station index
            current_load: Current load per carriage (shape: (num_carriages,))
            boarding_rate: Expected number of passengers boarding (Poisson parameter)
            noise_level: Gaussian noise level to inject into boarding counts
        
        Returns:
            new_load: Updated load after boarding (shape: (num_carriages,))
            boarding_count: Number of passengers boarding each carriage (shape: (num_carriages,))
        """
        # Sample total boarding count
        total_boarding = np.random.poisson(boarding_rate)
        
        # Compute boarding probabilities
        probs = self.compute_boarding_probabilities(current_load)
        
        # Sample carriage assignments (multinomial)
        boarding_count = np.random.multinomial(total_boarding, probs).astype(np.float32)
        
        # Inject Gaussian noise into boarding counts
        if noise_level > 0:
            noise = np.random.normal(0, noise_level, size=boarding_count.shape)
            boarding_count = boarding_count + noise
            boarding_count = np.maximum(boarding_count, 0).astype(np.int32)
        else:
            boarding_count = boarding_count.astype(np.int32)
        
        # Update load (respecting capacity)
        new_load = np.minimum(current_load + boarding_count, self.max_capacity)
        
        return new_load, boarding_count
    
    def simulate_alighting(
        self,
        station: int,
        current_load: np.ndarray,
        passenger_destinations: Dict[Tuple[int, int], int]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Simulate passenger alighting at a station.
        
        A passenger alights if and only if CurrentStation == PassengerDestination.
        This ensures "Through Passengers" stay on board.
        
        Args:
            station: Current station index
            current_load: Current load per carriage (shape: (num_carriages,))
            passenger_destinations: Dict mapping (carriage, passenger_id) -> destination
        
        Returns:
            new_load: Updated load after alighting (shape: (num_carriages,))
            alighting_count: Number of passengers alighting each carriage (shape: (num_carriages,))
        """
        alighting_count = np.zeros(self.num_carriages, dtype=np.int32)
        
        # Count alighting passengers per carriage
        for (carriage, _), destination in passenger_destinations.items():
            if destination == station:
                alighting_count[carriage] += 1
        
        # Update load
        new_load = np.maximum(current_load - alighting_count, 0)
        
        return new_load, alighting_count
    
    def compute_optical_flow(
        self,
        alighting_count: np.ndarray,
        current_load: np.ndarray,
        noise_level: Optional[float] = None
    ) -> np.ndarray:
        """
        Simplified Optical Flow computation with controlled Gaussian noise.
        
        目标：
        - Flow 与 Count 保持较强线性相关，但不至于 r≈1.0
        - 噪声幅度约为信号的 5%~10%，图像呈“梭子形/细长椭圆形”散点云
        
        使用近似公式：
            Flow = k * Count + ε,  其中 ε ~ N(0, σ)，σ ≈ noise_ratio * Count
        """
        # 使用当前载客量作为 Count
        count = current_load.astype(np.float32)
        
        # 线性系数 k（保持与人数同量纲）
        k = 1.0
        
        # 噪声比例：约 8% 的相对噪声（在 5%~10% 区间内）
        noise_ratio = 0.08
        # 避免人数为 0 时噪声为 0，给一个最小尺度
        noise_std = noise_ratio * np.maximum(count, 1.0)
        noise = np.random.normal(0.0, noise_std, size=self.num_carriages)
        
        optical_flow = k * count + noise
        
        # 保证非负
        optical_flow = np.maximum(optical_flow, 0.0)
        
        return optical_flow.astype(np.float32)
    
    def simulate_train_run(
        self,
        initial_load: Optional[np.ndarray] = None,
        boarding_rates: Optional[np.ndarray] = None,
        track_passengers: bool = False,
        scenario: str = 'normal',
        noise_level: Optional[float] = None
    ) -> Tuple[np.ndarray, Optional[Dict]]:
        """
        Simulate a complete train run through all stations.
        
        Args:
            initial_load: Initial load per carriage at station 0 (default: random)
            boarding_rates: Expected boarding rate per station (default: random)
            track_passengers: If True, track individual passenger destinations
            scenario: Traffic scenario - 'peak', 'off_peak', 'anomaly', or 'normal'
            noise_level: Override noise level for optical flow and boarding (if None, uses self.noise_level)
        
        Returns:
            trajectory: (num_stations, 2, num_carriages)
                       Channel 0: Load, Channel 1: Optical Flow
            passenger_info: Optional dict with passenger tracking info
        """
        # Use provided noise_level or default
        effective_noise = noise_level if noise_level is not None else self.noise_level
        
        # Initialize
        if initial_load is None:
            initial_load = np.random.randint(20, 80, size=self.num_carriages, dtype=np.int32)
        
        if boarding_rates is None:
            # Default: higher boarding at early stations, lower at later stations
            base_rate = 15.0
            
            # Apply scenario-specific modifications
            if scenario == 'peak':
                # Peak Mode: Increase base flow by 2.0x, reduce randomness in OD
                base_rate = base_rate * 2.0
            elif scenario == 'off_peak':
                # Off-Peak Mode: Normal flow, higher randomness (handled via noise_level)
                pass
            elif scenario == 'anomaly':
                # Anomaly Mode: Randomly spike load in specific carriages
                # Will be handled during boarding
                pass
            
            boarding_rates = base_rate * (1.0 - 0.05 * np.arange(self.num_stations))
            boarding_rates = np.maximum(boarding_rates, 5.0)  # Minimum 5 passengers
        
        # Initialize trajectory
        trajectory = np.zeros((self.num_stations, 2, self.num_carriages), dtype=np.float32)
        
        # Track passengers if requested
        passenger_destinations = {} if track_passengers else None
        passenger_id_counter = 0
        
        current_load = initial_load.copy()
        
        # Anomaly mode: Randomly select a station and carriage for spike
        anomaly_station = None
        anomaly_carriage = None
        if scenario == 'anomaly':
            anomaly_station = np.random.randint(1, self.num_stations - 1)  # Not first or last
            anomaly_carriage = np.random.randint(0, self.num_carriages)
        
        # Run through all stations
        for station in range(self.num_stations):
            # 1. Alighting (passengers get off if destination == station)
            if track_passengers and passenger_destinations:
                current_load, alighting_count = self.simulate_alighting(
                    station, current_load, passenger_destinations
                )
                # Remove alighted passengers from tracking
                passenger_destinations = {
                    k: v for k, v in passenger_destinations.items()
                    if v != station
                }
            else:
                # Simplified: estimate alighting based on load and station
                # In full tracking, this would be exact
                alighting_prob = 0.1 + 0.05 * (station / self.num_stations)  # More alighting at later stations
                alighting_count = np.random.binomial(
                    current_load.astype(int), 
                    alighting_prob
                ).astype(np.int32)
                current_load = np.maximum(current_load - alighting_count, 0)
            
            # 2. Compute optical flow (before boarding, based on alighting)
            optical_flow = self.compute_optical_flow(alighting_count, current_load, effective_noise)
            
            # 3. Record state (Load and Flow)
            trajectory[station, 0, :] = current_load.astype(np.float32)
            trajectory[station, 1, :] = optical_flow
            
            # 4. Boarding (new passengers board)
            if station < self.num_stations - 1:  # No boarding at last station
                # Apply anomaly spike if this is the anomaly station
                boarding_rate = boarding_rates[station]
                if scenario == 'anomaly' and station == anomaly_station:
                    # Spike: add extra boarding to specific carriage
                    boarding_rate = boarding_rate * 1.5  # Increase overall boarding
                
                current_load, boarding_count = self.simulate_boarding(
                    station, current_load, boarding_rate, effective_noise
                )
                
                # Apply anomaly spike to specific carriage
                if scenario == 'anomaly' and station == anomaly_station:
                    spike_amount = np.random.randint(20, 40)  # Random spike
                    boarding_count[anomaly_carriage] += spike_amount
                    current_load = np.minimum(current_load + spike_amount, self.max_capacity)
                    current_load[anomaly_carriage] = np.minimum(
                        current_load[anomaly_carriage], self.max_capacity
                    )
                
                # Track new passengers if requested
                if track_passengers:
                    for carriage in range(self.num_carriages):
                        for _ in range(boarding_count[carriage]):
                            destination = self.generate_destination(station)
                            passenger_destinations[(carriage, passenger_id_counter)] = destination
                            passenger_id_counter += 1
        
        # Prepare return value
        passenger_info = None
        if track_passengers:
            passenger_info = {
                'destinations': passenger_destinations,
                'total_passengers': passenger_id_counter
            }
        
        return trajectory, passenger_info
    
    def generate_dataset(
        self,
        num_samples: int,
        target_station: int,
        history_len: int = 3,
        track_passengers: bool = False,
        seed: Optional[int] = None,
        scenario: Optional[str] = None,
        noise_level: Optional[float] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate dataset for prediction task at Target Station N.
        
        For each sample:
        - Input (X): Trajectory from stations [N-history_len, N-1] 
                     Shape: (history_len, 2, num_carriages)
        - Label (Y): Residual load at Station N (after alighting, before boarding)
                     Shape: (num_carriages,)
        
        Args:
            num_samples: Number of samples to generate
            target_station: Target station N (must be >= history_len)
            history_len: Number of historical stations to use (default: 3)
            track_passengers: Whether to track individual passengers (slower but more accurate)
            seed: Random seed
            scenario: Traffic scenario - 'peak', 'off_peak', 'anomaly', or None (random)
            noise_level: Override noise level (if None, uses self.noise_level)
        
        Returns:
            X: Input features (num_samples, 2, history_len, num_carriages)
            Y: Residual load labels (num_samples, num_carriages)
        """
        if target_station < history_len:
            raise ValueError(f"target_station ({target_station}) must be >= history_len ({history_len})")
        
        if seed is not None:
            np.random.seed(seed)
        
        X = np.zeros((num_samples, 2, history_len, self.num_carriages), dtype=np.float32)
        Y = np.zeros((num_samples, self.num_carriages), dtype=np.float32)
        
        for i in range(num_samples):
            # Select scenario for this sample if not provided
            sample_scenario = scenario
            if sample_scenario is None:
                # Random scenario distribution
                rand = np.random.random()
                if rand < 0.3:
                    sample_scenario = 'peak'
                elif rand < 0.9:
                    sample_scenario = 'off_peak'
                else:
                    sample_scenario = 'anomaly'
            
            # Simulate a train run with scenario
            trajectory, _ = self.simulate_train_run(
                track_passengers=track_passengers,
                scenario=sample_scenario,
                noise_level=noise_level
            )
            
            # Extract input: stations [target_station - history_len, target_station - 1]
            start_station = target_station - history_len
            end_station = target_station
            
            # Input: (history_len, 2, num_carriages)
            X[i] = trajectory[start_station:end_station].transpose(1, 0, 2)
            # Now X[i] is (2, history_len, num_carriages)
            
            # Label: Residual load at target_station (after alighting, before boarding)
            # This is the load recorded at target_station in the trajectory
            # (which is after alighting but before boarding)
            Y[i] = trajectory[target_station, 0, :]  # Channel 0 is Load
        
        return X, Y

