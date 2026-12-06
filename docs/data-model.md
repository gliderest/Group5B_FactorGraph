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

TODO (planned: 3D kinematics, IMU bias random walk, GPS outages, GPS outliers/multipath, and time synchronization / lever-arm offsets).

## Real-world justification

- High-rate IMU (50 Hz) combined with low-rate GPS (2 Hz) reflects typical UAV/UGV sensor rates where dead-reckoning drifts rapidly without periodic global position updates.
- White Gaussian noise models represent nominal datasheet sensor noise before adding colored bias drift or environmental faults in the advanced model.

## Model limitations

The current baseline model does **not** simulate:
- 3D attitude (roll, pitch), gravity vector, or Earth rotation.
- Time-varying IMU biases (accelerometer/gyroscope bias random walk) or scale-factor errors.
- GPS signal outages, multipath outliers, non-Gaussian noise, sensor time-offset, or IMU–GPS lever-arm offset.
