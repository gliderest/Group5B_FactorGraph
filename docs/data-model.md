# Data model

## Baseline

The baseline data generator ([`src/data_generator/baseline_generator.py`](../src/data_generator/baseline_generator.py)) synthesizes a 2D trajectory for an autonomous vehicle / UAV with high-rate inertial measurements (IMU) and low-rate GPS observations.

### 1. Ground-truth trajectory generation
Three smooth ($C^\infty$) trajectory modes are supported over $t \in [0, T]$ (default $T = 30.0\text{ s}$):
- **`preset`**:
  - `figure8`: $x(t) = 30\sin(0.2t)$, $y(t) = 15\sin(0.4t)$
  - `circle`: $x(t) = 25\cos(0.2t)$, $y(t) = 25\sin(0.2t)$
- **`random_fourier`**: truncated Fourier series with `n_harmonics = 3`, random amplitudes, frequencies, and phases controlled by `--seed`.
- **`custom_equation`**: user-defined expressions $x(t), y(t)$ (via `--x-expr`, `--y-expr`), analytically differentiated twice using `sympy.diff` to obtain exact velocity $\mathbf{v}(t) = [\dot{x}, \dot{y}]^T$ and world acceleration $\mathbf{a}_w(t) = [\ddot{x}, \ddot{y}]^T$.

From $(x, y, \dot{x}, \dot{y}, \ddot{x}, \ddot{y})$, the remaining ground-truth states are derived analytically:
- Heading: $\theta(t) = \text{unwrap}(\operatorname{atan2}(v_y, v_x))$
- Yaw rate: $\omega(t) = \frac{v_x a_y - v_y a_x}{v_x^2 + v_y^2 + 10^{-9}}$

### 2. Sensor models (IMU + GPS)
- **IMU** (default `imu_hz = 50.0` Hz):
  - True body-frame acceleration: $\mathbf{a}_b(t) = R(\theta(t))^T \mathbf{a}_w(t)$, where $R(\theta)$ is the 2D rotation matrix from body to world frame.
  - Measured accelerometer: $\tilde{\mathbf{a}}_b(t_k) = \mathbf{a}_b(t_k) + \mathbf{n}_a$, with $\mathbf{n}_a \sim \mathcal{N}(\mathbf{0}, \sigma_a^2 I_2)$, default $\sigma_a = 0.15\text{ m/s}^2$.
  - Measured gyroscope: $\tilde{\omega}(t_k) = \omega(t_k) + n_\omega$, with $n_\omega \sim \mathcal{N}(0, \sigma_\omega^2)$, default $\sigma_\omega = 0.02\text{ rad/s}$.
- **GPS** (default `gps_hz = 2.0` Hz):
  - Downsampled from IMU timestamps with step $\text{round}(f_{\text{imu}} / f_{\text{gps}})$.
  - Measured position: $\tilde{\mathbf{p}}_{\text{gps}}(t_m) = \mathbf{p}_{\text{true}}(t_m) + \mathbf{n}_p$, with $\mathbf{n}_p \sim \mathcal{N}(\mathbf{0}, \sigma_{\text{gps}}^2 I_2)$, default $\sigma_{\text{gps}} = 1.2\text{ m}$.

### 3. Output dataset format
Each generated dataset is saved as a folder containing separated CSV files and metadata:
- `imu.csv`: columns `t, ax, ay, gyro`
- `gps.csv`: columns `t, x, y`
- `ground_truth.csv`: columns `t, x, y, vx, vy, theta, omega`
- `metadata.json`: generation mode, equation description, sampling rates, noise standard deviations, and seed.

## Advanced model

The v1 full 3D (6-DoF) generator ([`src/data_generator/advanced_generator.py`](../src/data_generator/advanced_generator.py)) extends the baseline to realistic UAV/UGV inertial-GPS scenarios in the ENU world frame ($\mathbf{g} = [0, 0, -9.81]^T\text{ m/s}^2$):

1. **6-DoF Trajectory & Attitude**:
   - Supports 3D `preset` (`spiral_3d`, `figure8_3d`), `random_fourier`, and `custom_equation` (`x(t), y(t), z(t)`).
   - Smooth ZYX Euler attitude (`roll, pitch, yaw`) computed from velocity and lateral turn acceleration, with exact discrete-time body angular velocity $\boldsymbol{\omega}_b(t_k)$ derived from $R_{wb}(t_k)^T R_{wb}(t_{k+1}) \in SO(3)$.
2. **IMU Sensor Model (100 Hz default)**:
   - Specific force: $\tilde{\mathbf{f}}_b(t_k) = R_{wb}(t_k)^T (\mathbf{a}_w(t_k) - \mathbf{g}) + \mathbf{b}_a(t_k) + \mathbf{n}_a$
   - Gyroscope: $\tilde{\boldsymbol{\omega}}_b(t_k) = \boldsymbol{\omega}_b(t_k) + \mathbf{b}_g(t_k) + \mathbf{n}_g$
   - **Bias drift**: Turn-on bias $\mathbf{b}(0) \sim \mathcal{N}(\mathbf{0}, \sigma_{b0}^2 I_3)$ plus random walk $\mathbf{b}_{k+1} = \mathbf{b}_k + \mathcal{N}(\mathbf{0}, \sigma_{rw}^2 \Delta t \, I_3)$.
3. **GPS Measurement Model (2 Hz default)**:
   - **Lever-arm offset** ($\mathbf{l}_b$): $\mathbf{p}_{\text{ant}}(t) = \mathbf{p}(t) + R_{wb}(t)\mathbf{l}_b$
   - **Time-sync offset** ($\Delta t_{\text{sync}}$): reported GPS timestamp $t_{\text{gps}} = t_{\text{imu}} + \Delta t_{\text{sync}}$
   - **Outages**: configurable `[start_s, end_s]` windows where GPS samples are dropped
   - **Outliers (multipath)**: with probability $p_{\text{outlier}}$, adds large heavy-tailed position error ($\sigma_{\text{outlier}} \approx 15\text{–}20\text{ m}$)
4. **Output CSV format (`data/advanced/<scenario_name>/`)**:
   - `imu.csv`: `t, ax, ay, az, gx, gy, gz`
   - `gps.csv`: `t, x, y, z`
   - `ground_truth.csv`: `t, x, y, z, vx, vy, vz, roll, pitch, yaw, bax, bay, baz, bgx, bgy, bgz`
   - `metadata.json`: full scenario parameters, noise/bias stds, `lever_arm_b`, `gps_time_offset_s`, `gps_outages`, `n_gps_outliers`.

## Real-world justification

- High-rate IMU (50–100 Hz) combined with low-rate GPS (2 Hz) reflects typical UAV/UGV sensor rates where dead-reckoning drifts rapidly without periodic global position updates.
- Bias random walk, gravity projection, lever-arm offset, time-synchronization lag, GPS outages (urban canyon/tunnels), and multipath outliers match the core challenges listed in `factor_graph.jpg` and standard MEMS-INS/GNSS literature.

## Model limitations

- **Baseline (`baseline_generator.py`)**: 2D only, no gravity, no IMU bias, no GPS outages/outliers, no lever-arm or time offset.
- **Advanced v1 (`advanced_generator.py`)**: Does not simulate Earth curvature/Coriolis terms (assumes local ENU tangent plane), IMU scale-factor/misalignment matrices, or barometric/magnetometer sensors.
