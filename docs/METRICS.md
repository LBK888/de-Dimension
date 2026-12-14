# Track metrics: definitions and formulas

*SOMTrack 3.2. Chinese version: [METRICS_TW.md](METRICS_TW.md).*

This page defines every metric SOMTrack computes from a coordinate table. It
also covers the cleaning that happens before any metric is computed. The code
is in `somtrack/cleaning.py` and `somtrack/metrics.py`, and the registry in
`metrics.py` is the source of names, units and one-line descriptions.
`tests/test_metrics.py` checks that every registered metric appears here.

Contents

1. [Notation](#1-notation)
2. [Before any metric: cleaning and recording-level settings](#2-before-any-metric-cleaning-and-recording-level-settings)
3. [The metrics](#3-the-metrics)
4. [Why the defaults changed in 3.2](#4-why-the-defaults-changed-in-32)
5. [Reproducing results from 3.1 and earlier](#5-reproducing-results-from-31-and-earlier)
6. [A compact set for animals that swim in bouts](#6-a-compact-set-for-animals-that-swim-in-bouts)

---

## 1. Notation

| Symbol | Meaning |
|---|---|
| $i = 0,\dots,n-1$ | detections of one track, in time order |
| $f_i,\ t_i$ | frame index and time (time unit $T$) of detection $i$ |
| $\mathbf p_i = (x_i, y_i)$ | position (length unit $L$) after calibration and despiking |
| step $i$ | the move from $\mathbf p_i$ to $\mathbf p_{i+1}$, $i = 0,\dots,n-2$ |
| $\Delta x_i,\ \Delta y_i,\ \Delta t_i$ | $x_{i+1}-x_i$, $y_{i+1}-y_i$, $t_{i+1}-t_i$ |
| $s_i$ | step length $\lVert \mathbf p_{i+1}-\mathbf p_i \rVert$ |
| $V_i$ | step $i$ is **valid**: $1 \le f_{i+1}-f_i \le g$, with $g$ = `max_step_frames` (default 1) |
| $v_i$ | speed $s_i / \Delta t_i$, defined for valid steps only |
| $v^*$ | movement threshold (a speed), see 2.4 |
| $M_i$ | step $i$ is **moving**: $V_i$ and $v_i > v^*$ |
| $S_i$ | step $i$ is **still**: $V_i$ and not $M_i$ |
| $T_V$ | valid time $\sum_{i: V_i} \Delta t_i$ |
| $\theta_i$ | heading $\operatorname{atan2}(\Delta y_i, \Delta x_i)$, defined for moving steps only |
| $\phi_i$ | turn $\operatorname{wrap}(\theta_{i+1}-\theta_i)$, defined when both headings exist; $\operatorname{wrap}$ maps into $[-180°, 180°)$ |
| $\bar{\Delta t}_i$ | $(\Delta t_i + \Delta t_{i+1})/2$ |
| $a_i$ | tangential acceleration $(v_{i+1}-v_i)/\bar{\Delta t}_i$ |
| $\omega_i$ | angular velocity $\phi_i / \bar{\Delta t}_i$ (deg/$T$) |
| $\alpha_i,\ j_i$ | $(\omega_{i+1}-\omega_i)$ and $(a_{i+1}-a_i)$, each divided by $(\bar{\Delta t}_i+\bar{\Delta t}_{i+1})/2$ |
| bout $b = 1,\dots,B$ | a maximal run of consecutive moving steps $a_b,\dots,e_b-1$, covering points $\mathbf p_{a_b},\dots,\mathbf p_{e_b}$ |
| $D_b$ | bout duration $\sum_{i=a_b}^{e_b-1} \Delta t_i$ |
| $d_b$ | bout displacement $\lVert \mathbf p_{e_b} - \mathbf p_{a_b} \rVert$ |
| $\psi_b$ | bout heading $\operatorname{atan2}(y_{e_b}-y_{a_b},\ x_{e_b}-x_{a_b})$ |
| $u_b$ | bout peak speed $\max_{a_b \le i < e_b} v_i$ |
| $\rho_b$ | reorientation $\operatorname{wrap}(\psi_{b+1}-\psi_b)$ |
| pause $k$ | a maximal run of consecutive still steps; $P_k$ its duration |
| $\gamma_i$ | body-axis angle (the `angle` column), an undirected axis |
| $n_{\min}$ | `min_events` (default 5) |

Statistics:

* $\operatorname{mean}$, $\operatorname{med}$ and $\operatorname{P}_q$ are the mean, median and $q$-th percentile, with numpy's linear interpolation.
* $\operatorname{SD}$ is the population SD (divisor $N$). *Sample SD* (divisor $N-1$) is named where it is used.
* $\operatorname{mean}^\tau$ and $\operatorname{SD}^\tau$ are the plain mean and SD by default. When `use_trimmed_stats` is on, they are taken over the central `trim_fraction` $q$ of the ranked values: ranks $\lfloor N(\tfrac12-\tfrac q2) \rfloor$ to $\lfloor N(\tfrac12+\tfrac q2) \rfloor$. Only metrics marked **τ** in the tables honour the setting.
* Circular: $\bar R\{\beta\} = \sqrt{\overline{\cos\beta}^{\,2} + \overline{\sin\beta}^{\,2}}$, circular mean $\operatorname{atan2}(\overline{\sin\beta}, \overline{\cos\beta})$, circular SD $\sqrt{-2\ln \bar R}$.
* Axial (undirected) angles in degrees: difference $\delta(\alpha,\beta) = \min(d,\ 180°-d)$ with $d = (\alpha-\beta) \bmod 180°$, which lies in $[0°, 90°]$. The axial mean of two angles is $\tfrac12 \operatorname{atan2}(\sin 2\alpha + \sin 2\beta,\ \cos 2\alpha + \cos 2\beta)$.
* A metric whose condition (for example "at least $n_{\min}$ turns") is not met is NaN. The preprocessing step later imputes or drops it.

---

## 2. Before any metric: cleaning and recording-level settings

### 2.1 Calibration

Without the "already calibrated" option, $x = x_\text{px} \cdot$ `pixel_size`, $t = t_\text{raw} \cdot$ `frame_interval`, and $f = \operatorname{round}(t_\text{raw})$. With it, $f = \operatorname{round}(t_\text{raw} / \texttt{frame\_interval})$. Area is scaled by `pixel_size`$^2$; major axis, minor axis and diameter are scaled by `pixel_size`. Rows are sorted by time.

### 2.2 Despiking (`despike`, default on)

Detection sometimes jumps to a wrong position for one frame and returns, giving the pattern A → B → A. Let $k$ be the last *kept* detection before $i$. Detection $i$ is a spike when frames $f_k,\dots,f_{i+1}$ are consecutive and

$$m_i = \min(\lVert\mathbf p_i-\mathbf p_k\rVert,\ \lVert\mathbf p_{i+1}-\mathbf p_i\rVert) > \epsilon
\quad\text{and}\quad
\lVert\mathbf p_{i+1}-\mathbf p_k\rVert < r\, m_i ,$$

where $\epsilon$ = `spike_min_px` · `pixel_size` (default 0.5 px) and $r$ = `spike_return_ratio` (default 0.25). A spike's position is replaced by linear interpolation in frame number between the kept detections around it.

Comparing with the last kept detection rather than the previous one handles alternation (A B A B A): every B is removed and every A is kept.

Why a spike is not movement: the detection goes out and comes back to within a quarter of the excursion in two frames. A real displacement that large would need two opposite, equally large steps in consecutive frames, which is how detection flicker looks rather than how an animal swims. A body bend in place can move the centroid in the same way. Removing that spike costs no displacement, because the animal ends where it started. Keeping it would add two false steps and two turns of about 180°.

### 2.3 Detection gaps (`max_step_frames`, default 1)

A step is valid only when $1 \le f_{i+1}-f_i \le g$. With $g = 1$, every missed frame makes the step across it invalid:

* The positions on both sides are **kept**, so position-based metrics (radius of gyration, hull, well position, MSD) use them all.
* The track is **not split**. It stays one sample.
* The step across the gap has no length, speed, heading or acceleration. It does not count as moving or as still, and it adds no time to $T_V$.
* Everything defined by consecutive steps is therefore interrupted at the gap: bouts, pauses, turns, acceleration, halts between bouts, and inter-bout intervals. The effect is as if the track were cut at the gap for those metrics.
* Nothing is interpolated across a gap. The despiker only acts on three consecutive frames.
* Lag-based metrics (MSD, autocorrelation times) place the values on a frame grid, so a pair that spans a gap is compared at its true time separation.

$g = 0$ switches the check off. That is the 3.1 behaviour: the jump across a gap is one step, whose speed is the mean over the gap and whose direction is the straight line between the two detections, and it enters the direction, turn, pause and bout statistics like any other step.

### 2.4 Movement threshold $v^*$

The first rule that applies sets the threshold:

1. `halt_speed_threshold` > 0: $v^*$ is that speed.
2. `auto_halt_threshold` off: $v^*$ = `halt_threshold_px` · `pixel_size` / $\Delta t_\text{frame}$, with a default of 1.5 px per frame.
3. `auto_halt_method = "turn"` (default): the **turn-coherence** threshold, computed from all tracks of the analysis (or from 400 tracks evenly sampled from them). For every pair of consecutive valid steps, take the step length $s_i$ in pixels, the next step length $s_{i+1}$, and the unrestricted turn $\lvert\operatorname{wrap}(\operatorname{atan2}_{i+1}-\operatorname{atan2}_i)\rvert$. For the step-size bins $(a_k, a_{k+1}]$ with edges 0.3, 0.5, 0.75, 1, 1.25, 1.5, 2, 3, 5, 10 and ∞ px:

   $$m_k = \operatorname{med}\{\text{turn}_i : a_k < s_i \le a_{k+1},\ s_{i+1} > a_k\},\qquad N_k = \#\{i : a_k < s_i \le a_{k+1}\}.$$

   The threshold step is $s^* = a_{k^*}$, where $k^*$ is the first bin from which every larger bin satisfies $m_j < 45°$ or $N_j < 50$, and at least one of them has $N_j \ge 50$. Then $v^* = s^* \cdot$ `pixel_size` / $\Delta t_\text{frame}$.

   Detection flicker reverses direction, so its turns sit near 180°. Real travel keeps its direction: with a 20° turn standard deviation the median turn is about 15°, while a random direction gives a median of 90°. 45° is halfway between coherent travel and random direction.
4. `auto_halt_method = "otsu"`, or the turn method finds no threshold: Otsu's split of the histogram of $\log_{10} v$ over valid steps (128 bins), capped at the median speed.
5. When both automatic methods fail, rule 2 applies.

$\Delta t_\text{frame}$ is `frame_interval`, or for calibrated times the median $\Delta t$ of valid steps. A step counts as moving when $v_i > v^*(1+10^{-9})$. Centroids often move by exactly one pixel, and this tolerance keeps such steps on the same side of a one-pixel threshold whatever the units.

The threshold and the method that set it are returned in `FeatureDataset.track_settings`, together with the bin table (`turn_table`) when the turn method was used.

### 2.5 Body-angle convention (`body_angle_convention`, default "auto")

Image coordinates have $y$ pointing down, but many programs report the ellipse angle with $y$ pointing up. Over clearly fast steps ($s_i > 2 s^*$), "auto" computes the median axial angle between travel direction and body axis under each convention:

* "same": $\delta(\operatorname{atan2}(\Delta y, \Delta x),\ \bar\gamma_i)$
* "flip_y": $\delta(\operatorname{atan2}(-\Delta y, \Delta x),\ \bar\gamma_i)$

Here $\bar\gamma_i$ is the axial mean of $\gamma_i$ and $\gamma_{i+1}$. Animals swim along their body axis, so the convention with the smaller median wins. Both medians are reported.

### 2.6 Wells (`arena = "wells"`)

The centre $\mathbf c$ and radius $R$ of every animal's well are found from the tracks of the same recording (same `source`):

1. For each track, the extent is $e_x = \operatorname{P}_{99.5}(x) - \operatorname{P}_{0.5}(x)$, likewise $e_y$, with midpoint $\mathbf m$.
2. The diameter $D$ is `well_diameter` if set. Otherwise it is $\operatorname{P}_{95}$ over tracks of $\max(e_x, e_y)$. $R = D/2$.
3. A track is *reliable* if $e_x \ge 0.8D$ and $e_y \ge 0.8D$. Its centre is $\mathbf m$.
4. For the other tracks, a well lattice is built from the reliable midpoints. Columns are clusters of midpoint $x$ separated by more than $D/2$, and rows likewise in $y$. The pitch is the median spacing, each spacing first divided by its integer multiple of the smallest one. Each coordinate of the track's median position goes to the nearest column or row within $0.6D$, or is extrapolated by whole pitches. The lattice centre is used if it lies within $0.6D$ of the track's median position; otherwise the track keeps its own midpoint. A larva resting at the wall sits $D/2$ from its centre, and the next well is about $1.35D$ away.

The column `well_centre_source` of the feature table says which rule placed each centre: `own extent` (step 3), `lattice` (step 4), or `own midpoint` (step 4 found no lattice centre close enough). The processing record gives the count of each. An `own midpoint` centre comes from a path that did not cover the well. For an animal that stayed at one wall it lies near that wall, so the metrics of §3.12 are measured from the wrong point. Check these animals, or exclude them.

With $r_i = \lVert\mathbf p_i - \mathbf c\rVert / R$, detections with $r_i > 1.3$ are *off-well*: they are not this animal in this well.

### 2.7 Track filters

* `min_spots`: tracks with fewer detections are dropped.
* `min_detected_fraction` (default 0): tracks with $n / (f^\text{rec}_\text{last} - f^\text{rec}_\text{first} + 1)$ below it are dropped. The denominator is the frame span of all tracks of the same recording.
* `drop_edge_margin`: detections within this many pixels of the image border are removed first.

---

## 3. The metrics

● = in the "Recommended" selection, (v1.2) = present in the ImageJ macro, **τ** = honours `use_trimmed_stats`. Units use $L$ for `length_unit` and $T$ for `time_unit`.

### 3.1 Basic kinematics

| Metric | Unit | Definition | Notes |
|---|---|---|---|
| `n_spots` | spots | $n$ | (v1.2) |
| `duration` | $T$ | $t_{n-1}-t_0$ | (v1.2); includes gaps |
| `avg_velocity` | $L/T$ | $\operatorname{mean}^\tau\{v_i : V_i\}$ | (v1.2) τ. Mixes pauses and detection jitter with travel; `distance_rate` and `speed_moving_mean` keep them apart |
| `std_velocity` | $L/T$ | $\operatorname{SD}^\tau\{v_i : V_i\}$ | (v1.2) τ |
| `avg_acce` | $L/T^2$ | $\operatorname{mean}^\tau\{a_i\}$ | (v1.2) τ. Close to 0 by construction: every speed-up is followed by a slow-down |
| `std_acce` | $L/T^2$ | $\operatorname{SD}^\tau\{a_i\}$ | (v1.2) τ |
| `accum_distance` | $L$ | $\sum_{i:V_i} s_i$ | (v1.2); grows with track length |
| `distance_rate` | $L/T$ | $\sum_{i:M_i} s_i \,/\, T_V$ | ● Multiply by 60 for per minute when $T$ = s |
| `speed_moving_mean` | $L/T$ | $\operatorname{mean}\{v_i : M_i\}$ | ● |
| `speed_moving_sd` | $L/T$ | sample $\operatorname{SD}\{v_i : M_i\}$ | ● needs ≥ 2 moving steps |
| `accel_abs_mean` | $L/T^2$ | $\operatorname{mean}\{\lvert a_i \rvert : M_i \lor M_{i+1}\}$ over defined $a_i$ | ● unsigned |

### 3.2 Angular / directional

Headings and turns come from moving steps only (`angles_from_moving_only`, default on). A still step therefore has no heading, where 3.1 read it as 0° through $\operatorname{atan2}(0,0)$.

| Metric | Unit | Definition | Notes |
|---|---|---|---|
| `avg_angv` | deg/$T$ | $\operatorname{mean}^\tau\{\omega_i\}$ | (v1.2) τ; near 0 unless the animal circles |
| `std_angv` | deg/$T$ | $\operatorname{SD}^\tau\{\omega_i\}$ | (v1.2) τ; equals `turn_sd` / $\Delta t_\text{frame}$ for regular frames |
| `avg_angacc` | deg/$T^2$ | $\operatorname{mean}^\tau\{\alpha_i\}$ | (v1.2) τ; needs three consecutive moving steps |
| `std_angacc` | deg/$T^2$ | $\operatorname{SD}^\tau\{\alpha_i\}$ | (v1.2) τ |
| `avg_meander` | deg/$L$ | $\operatorname{mean}^\tau\{\lvert\phi_i\rvert / (s_i+s_{i+1})\}$ | (v1.2) ● τ; needs ≥ $n_{\min}$ turns |
| `std_meander` | deg/$L$ | $\operatorname{SD}^\tau\{\lvert\phi_i\rvert / (s_i+s_{i+1})\}$ | (v1.2) ● τ |
| `mean_heading` | deg | circular mean of $\{\theta_i\}$ | the macro averaged angles linearly |
| `heading_R` | 0–1 | $\bar R\{\theta_i\}$ | ● 1 = one constant bearing |
| `heading_circ_sd` | deg | $\sqrt{-2\ln \bar R\{\theta_i\}}$ | ● |
| `rayleigh_p` | p | $R_N = N\bar R$, $p = \exp\!\big(\sqrt{1+4N+4(N^2-R_N^2)} - (1+2N)\big)$ | Zar's approximation (eq. 27.4); $N \ge 3$ headings. Before 3.3, $Z = N\bar R^2$ stood in place of $R_N$, which made p far too large |
| `turn_abs_mean` | deg | $\operatorname{mean}\{\lvert\phi_i\rvert\}$ | ● needs ≥ $n_{\min}$ turns |
| `turn_sd` | deg | sample $\operatorname{SD}\{\phi_i\}$ | ● |
| `turn_bias` | deg | circular mean of $\{\phi_i\}$ | ● sign: + = clockwise on screen when $y$ points down |
| `turn_kurtosis` | – | $\operatorname{mean}\{(\phi_i-\bar\phi)^4\}/\operatorname{SD}^4 - 3$ | ● needs ≥ max($n_{\min}$, 4) turns |
| `turn_entropy` | bits | $-\sum_k p_k \log_2 p_k$, $p_k$ = share of turns in 20° bin $k$ of $[-180°, 180°]$ | ● |

### 3.3 Bout structure

A bout is a maximal run of consecutive moving steps. A gap or a still step ends it.

| Metric | Unit | Definition | Notes |
|---|---|---|---|
| `bout_displacement_mean` | $L$ | $\operatorname{mean}_b\, d_b$ | ● $B \ge 1$ |
| `bout_peak_speed_mean` | $L/T$ | $\operatorname{mean}_b\, u_b$ | ● $B \ge 1$ |
| `bout_disp_p90` | $L$ | $\operatorname{P}_{90}\{d_b\}$ | ● $B \ge n_{\min}$ |
| `bout_peak_speed_p90` | $L/T$ | $\operatorname{P}_{90}\{u_b\}$ | ● $B \ge n_{\min}$ |
| `ibi_median` | $T$ | $\operatorname{med}\, I$, with $I = \{t_{a_{b+1}} - t_{a_b} : V_i \text{ for all } a_b \le i < a_{b+1}\}$ | ● $\lvert I\rvert \ge \max(n_{\min}, 2)$; an interval containing a gap is left out |
| `ibi_cv` | – | sample $\operatorname{SD}(I) / \operatorname{mean}(I)$ | ● |
| `ibi_burstiness` | −1..1 | $(\sigma_I-\mu_I)/(\sigma_I+\mu_I)$, $\sigma_I$ population SD | ● > 0: bouts come in clusters, < 0: regular |
| `reorient_abs_mean` | deg | $\operatorname{mean}_b \lvert\rho_b\rvert$ | ● $B-1 \ge n_{\min}$; consecutive bouts, also across a gap |
| `reorient_bias` | −1..1 | $(N_+ - N_-)/(N_+ + N_-)$, $N_\pm = \#\{b : \rho_b \gtrless 0\}$ | ● + = clockwise on screen when $y$ points down |
| `bout_heading_R` | 0–1 | $\bar R\{\psi_b\}$ | ● $B \ge n_{\min}$ |
| `turn_frac` | 0–1 | $\operatorname{mean}_j [\lvert\rho'_j\rvert > \theta_\text{turn}]$ | ● see below |
| `turn_chain_same` | 0–1 | $\operatorname{mean}\{[\operatorname{sgn}\rho'_j = \operatorname{sgn}\rho'_{j+1}] : \text{both are turns}\}$ | ● ≥ $n_{\min}$ turn pairs; 0.5 = no chaining |
| `laterality_abs` | 0–1 | $\lvert N^\text{turn}_+ - N^\text{turn}_-\rvert / N^\text{turn}$ | ● ≥ $n_{\min}$ turns; 0 = balanced |

The last three metrics use only **clearly displacing bouts**, those with $d_b \ge k\,s^*$, where $k$ = `real_bout_factor` (default 2) and $s^* = v^* \Delta t_\text{frame}$. $\rho'_j$ is the reorientation between consecutive such bouts, and a turn is $\lvert\rho'_j\rvert > \theta_\text{turn}$, with `turn_threshold_deg` defaulting to 30°. Bouts of about one threshold are mostly detection hopping, which would look like alternating turns. At least $n_{\min}$ reorientations $\rho'$ are needed.

### 3.4 Intermittency

| Metric | Unit | Definition | Notes |
|---|---|---|---|
| `avg_haltT` | $T$ | $\operatorname{mean}_k P_k$ | (v1.2); same as `mean_pause_duration` (0 when there is no pause) |
| `std_haltT` | $T$ | $\operatorname{SD}_k P_k$ | (v1.2) |
| `fraction_moving` | 0–1 | $\sum_{i:M_i}\Delta t_i \,/\, T_V$ | ● |
| `bout_rate` | $1/T$ | $B / T_V$ | ● ×60 for per minute when $T$ = s |
| `stop_frequency` | $1/T$ | $\#\{i : M_i \land V_{i+1} \land \neg M_{i+1}\} / T_V$ | nearly equal to `bout_rate` |
| `mean_run_duration` | $T$ | $\operatorname{mean}_b D_b$ | ● NaN without bouts |
| `mean_pause_duration` | $T$ | $\operatorname{mean}_k P_k$ | 0 without pauses |
| `halt_duration_median` | $T$ | $\operatorname{med}\{t_{a_{b+1}} - t_{e_b} : V_i \text{ for all } e_b \le i < a_{b+1}\}$ | ● pauses *between two bouts*; one broken by a gap is left out |
| `burstiness` | −1..1 | $(\sigma_D-\mu_D)/(\sigma_D+\mu_D)$ over bout durations | ● $B > 2$ (Goh & Barabási 2008) |
| `memory_coefficient` | −1..1 | $\operatorname{mean}[(D_b-\mu^{(1)})(D_{b+1}-\mu^{(2)})] / (\sigma^{(1)}\sigma^{(2)})$ | $B > 3$; $\mu^{(1)},\sigma^{(1)}$ over $D_1..D_{B-1}$, $\mu^{(2)},\sigma^{(2)}$ over $D_2..D_B$ |

### 3.5 Activity over time

$[t^\text{rec}_0, t^\text{rec}_1]$ is the time span of the recording, taken over all of its tracks. A step belongs to the time of its start, $t_i$. $W$ is `activity_bin` (default 60 $T$).

| Metric | Unit | Definition | Notes |
|---|---|---|---|
| `activity_late_early_log` | ln | $\ln\dfrac{F_\text{late}+0.005}{F_\text{early}+0.005}$, with $F_h = \sum_{i \in h, M_i}\Delta t_i / \sum_{i\in h, V_i}\Delta t_i$ | ● halves split at $(t^\text{rec}_0+t^\text{rec}_1)/2$; each half needs > $W$ of valid time |
| `activity_bin_cv` | – | sample $\operatorname{SD}(r_w)/\operatorname{mean}(r_w)$, $r_w = \sum_{i \in w, M_i} s_i / \sum_{i\in w, V_i}\Delta t_i$ | ● bins $w = \lfloor (t_i - t^\text{rec}_0)/W \rfloor$ with ≥ $W/2$ valid time; needs ≥ 5 such bins |
| `longest_rest` | $T$ | $\max_k P_k$ | ● 0 if there is no pause |
| `long_rest_frac` | 0–1 | $\sum_{k: P_k \ge L_\text{rest}} P_k \,/\, T_V$ | ● $L_\text{rest}$ = `long_rest_time` (default 5 $T$) |

### 3.6 Path geometry

| Metric | Unit | Definition | Notes |
|---|---|---|---|
| `net_displacement` | $L$ | $\lVert \mathbf p_{n-1} - \mathbf p_0 \rVert$ | ● |
| `straightness` | 0–1 | `net_displacement` / `accum_distance` | ● |
| `tortuosity` | – | `accum_distance` / `net_displacement` | |
| `sinuosity` | $L^{-1/2}$ | $1.18\,\sigma_\phi / \sqrt{\bar s_M}$ | ● $\sigma_\phi$: population SD of turns in radians; $\bar s_M$: mean moving step length (Bovet & Benhamou 1988) |
| `radius_gyration` | $L$ | $\sqrt{\operatorname{mean}_i \lVert \mathbf p_i - \bar{\mathbf p} \rVert^2}$ | ● all positions |
| `hull_area` | $L^2$ | area of the convex hull of $\{\mathbf p_i\}$ | ● |
| `hull_perimeter` | $L$ | perimeter of that hull | |
| `exploration_ratio` | – | `hull_area` / $(\pi\,$`radius_gyration`$^2)$ | ● |
| `bbox_aspect` | – | $\sqrt{\lambda_1/\lambda_2}$, eigenvalues of the covariance of $\{\mathbf p_i\}$ | ● |
| `fractal_dimension` | – | $\log_{10} N \,/\, \big(\log_{10} N + \log_{10}(d_\text{max} / L_\text{path})\big)$ | ● Katz; $N$ valid steps, $L_\text{path}$ = `accum_distance`, $d_\text{max} = \max_i \lVert\mathbf p_i - \mathbf p_0\rVert$ |

### 3.7 Diffusion (MSD)

Positions are placed on the frame grid $\mathbf p(f)$, with missed frames left empty. For lags $\ell$, the distinct values of $\operatorname{round}(10^{u})$ for 20 values of $u$ evenly spaced from 0 to $\log_{10}\ell_\text{max}$, with $\ell_\text{max} = \max(3, \lfloor 0.25 F \rfloor)$ and $F$ the frames spanned:

$$\operatorname{MSD}(\ell) = \operatorname{mean}_f \lVert \mathbf p(f+\ell) - \mathbf p(f) \rVert^2 \quad\text{over pairs detected at both ends (at least 3).}$$

A least-squares line $\ln\operatorname{MSD} = \alpha \ln(\ell\,\Delta t_\text{frame}) + c$ is fitted over at least 4 lags; the track needs $n \ge 12$.

| Metric | Unit | Definition | Notes |
|---|---|---|---|
| `msd_alpha` | – | $\alpha$ | ● 1 Brownian, > 1 super-diffusive, < 1 confined |
| `msd_D` | $L^2/T^\alpha$ | $e^{c}/4$ | ● |
| `msd_r2` | – | $R^2$ of the fit | |

### 3.8 Persistence and memory

| Metric | Unit | Definition | Notes |
|---|---|---|---|
| `dir_autocorr_time` | $T$ | first lag where $C(\ell) = \operatorname{mean}_f \cos(\theta(f+\ell) - \theta(f)) < 1/e$, interpolated linearly between $\ell-1$ and $\ell$ (with $C(0) = 1$), times $\Delta t_\text{frame}$ | ● headings on the frame grid; each lag needs ≥ 10 pairs, else NaN; $(n/2)\Delta t$ if the curve never crosses $1/e$ |
| `persistence_length` | $L$ | `dir_autocorr_time` × `speed_moving_mean` | ● |
| `vel_autocorr_time` | $T$ | as above with $\rho(\ell) = \operatorname{mean}_f [(v(f)-\bar v)(v(f+\ell)-\bar v)] / \operatorname{SD}(v)^2$ | |
| `speed_hurst` | – | DFA-1 exponent of the valid-speed series: slope of $\ln F(w)$ against $\ln w$ | ● 12 log-spaced windows $w$ from 8 to $N/4$; $F(w)$ is the RMS residual of linear fits to the integrated, mean-removed series in non-overlapping windows; needs $N \ge 32$ |

### 3.9 Speed distribution

| Metric | Unit | Definition | Notes |
|---|---|---|---|
| `speed_max` | $L/T$ | $\operatorname{P}_{95}\{v_i : V_i\}$ | ● robust to remaining tracking spikes |
| `speed_cv` | – | $\operatorname{SD}/\operatorname{mean}$ of $\{v_i : V_i\}$ | ● |
| `speed_skew` | – | $\operatorname{mean}\{((v_i-\bar v)/\operatorname{SD})^3\}$ | |
| `accel_rms` | $L/T^2$ | $\sqrt{\operatorname{mean}\{a_i^2\}}$ | ● |
| `jerk_rms` | $L/T^3$ | $\sqrt{\operatorname{mean}\{j_i^2\}}$ | ● |

### 3.10 Oscillation and biophysics

The spectral metrics use a periodogram: mean removed, Hann window, $P(f) = \lvert\operatorname{FFT}\rvert^2$ with the zero frequency removed, sampling rate $1/\Delta t_\text{frame}$, at least 16 values. For the turning series, $\omega_i$ is set to 0 for a pair of valid steps that has no turn, because a still animal does not turn. Pairs across a gap are left out.

| Metric | Unit | Definition | Notes |
|---|---|---|---|
| `beat_frequency` | $1/T$ | $f^* = \arg\max_f P_\omega(f)$ | ● |
| `beat_power_ratio` | 0–1 | $P_\omega(f^*) / \sum_f P_\omega(f)$ | ● |
| `speed_dominant_freq` | $1/T$ | $\arg\max_f P_v(f)$ over valid speeds | |
| `lateral_amplitude` | $L$ | $A = \sqrt{\operatorname{mean}_i \lVert \mathbf p_i - \tilde{\mathbf p}_i \rVert^2}$, $\tilde{\mathbf p}$ = moving average over $w = \max(5, \min(\lfloor n/3\rfloor, 31))$ points, made odd | ● |
| `strouhal` | – | $f^* \cdot 2A / U$, $U$ = `speed_moving_mean` | ● |
| `reynolds` | – | $\rho_w U \ell_b / \mu_w$, water at 25 °C ($\rho_w$ = 997 kg m⁻³, $\mu_w$ = 8.9·10⁻⁴ Pa s) | ● $\ell_b$ = median major axis or diameter; lengths converted to metres from `length_unit` |
| `speed_bodylengths` | BL/$T$ | $U / \ell_b$ | ● |

### 3.11 Position

| Metric | Unit | Definition | Notes |
|---|---|---|---|
| `avg_X` | $L$ | $\operatorname{mean}_i (x_i - \min x)$ | (v1.2) |
| `avg_Y` | $L$ | $\operatorname{mean}_i (y_i - \min y)$ | (v1.2) |
| `XYdispersion` | $L$ | $\sqrt{\operatorname{SD}(x)\operatorname{SD}(y)}$ | (v1.2) ● |

### 3.12 Position in the well (`arena = "wells"`)

$r_i = \lVert \mathbf p_i - \mathbf c\rVert / R$ (see 2.6). A detection is *in-well* when $r_i \le 1.3$. The central disc $r < 0.5$ holds a quarter of the well area.

**Wall zone.** A position is near the wall when $r_i > \rho$. By default $\rho = 1/\sqrt2 \approx 0.707$, the outer ring that holds half of the well area. With `edge_width` $w > 0$ the ring has a fixed width instead, measured inward from the reachable radius: $\rho = \max(0,\ 1 - w/R)$, with $w$ in the length unit (`edge_width_unit = "length"`) or $w$ = `edge_width` × `body_length` (`edge_width_unit = "body"`). $R$ is the radius the animals' centres reach (2.6), not the radius of the well floor, so $w$ is measured from where the centre stops, not from the wall itself.

Why a fixed width: in wild-type larval zebrafish the wall turns moving steps along it (the tangential bias of moving steps, measured against the null below) over about one body length from the reachable radius, and this held in 16-mm wells ($R \approx 1.9$ body lengths) and in 35-mm wells ($R \approx 3.5$–3.9 body lengths). As a fraction of $R$ the same zone spans 0.10–0.54, so no single fraction of the radius describes "near the wall" in both plates.

**Chance level** (`edge_null` = $n > 0$). The equal-area ring does not make 0.5 the chance level: an animal that swims in straight bouts and ignores the wall still collects at it. Each animal is therefore compared with $n$ copies of itself. A copy starts where the animal starts and makes the same steps, but every bout (a run of moving steps $M_i$) is turned by its own angle $\phi \sim U(0, 2\pi)$, so bout lengths, timing and curvature are kept and only the direction relative to the wall is lost. Still steps, jitter below the movement threshold and detection gaps leave a copy where it is. A step that would take a copy beyond $r = 1$ ends against the wall (`edge_null_wall = "slide"`) or is mirrored back, $r \to 2 - r$ (`"reflect"`). Random angles come from a generator seeded with `edge_null_seed` and a CRC32 of the track's uid, so a run is reproducible and does not depend on the order of the tracks.

| Metric | Unit | Definition | Notes |
|---|---|---|---|
| `edge_frac` | 0–1 | $\operatorname{mean}\{[r_i > \rho] : \text{in-well}\}$ | ● thigmotaxis; $\rho = 1/\sqrt2$ unless `edge_width` is set |
| `edge_frac_moving` | 0–1 | $\operatorname{mean}\{[(r_i+r_{i+1})/2 > \rho] : M_i,\ \text{both ends in-well}\}$ | ● ≥ $n_{\min}$ such steps |
| `edge_frac_null` | 0–1 | $\frac1n \sum_{j=1}^{n} \operatorname{mean}\{[r^{(j)}_i > \rho] : \text{in-well}\}$, $r^{(j)}$ = radial position of copy $j$ | `edge_null` > 0; the frames counted are the animal's in-well frames |
| `edge_frac_excess` | −1–1 | `edge_frac` − `edge_frac_null` | `edge_null` > 0; > 0 = more time near the wall than the animal's own swimming gives |
| `r_norm_mean` | 0–1 | $\operatorname{mean}\{r_i : \text{in-well}\}$ | ● |
| `centre_entry_rate` | $1/T$ | $\#\{i : V_i,\ \neg C_i,\ C_{i+1}\} / T_V$, with $C_i$: $r_i < 0.5$ and in-well | ● ×60 for per minute when $T$ = s |
| `well_coverage` | 0–1 | (cells whose centre lies within $R$ that hold some $\mathbf p_i$ with $r_i \le 1$) / (cells whose centre lies within $R$) | ● square cells of side `coverage_cell` (default $D/16$), anchored at $\mathbf c$; a rim cell centred outside $R$ is not counted, so the value cannot exceed 1 |

### 3.13 Morphology and intensity

These metrics need the corresponding columns: `area`, `major`, `minor`, `angle`, `intensity_mean` or `intensity_std`.

| Metric | Unit | Definition | Notes |
|---|---|---|---|
| `avg_Area` | $L^2$ | $\operatorname{mean}^\tau$ of area over all detections | (v1.2) ● τ |
| `std_Area` | $L^2$ | $\operatorname{SD}^\tau$ of area | (v1.2) ● τ |
| `avg_Major` | $L$ | $\operatorname{mean}^\tau$ of major axis | (v1.2) ● τ |
| `std_Major` | $L$ | $\operatorname{SD}^\tau$ of major axis | (v1.2) ● τ |
| `avg_Minor` | $L$ | $\operatorname{mean}^\tau$ of minor axis | (v1.2) ● τ |
| `std_Minor` | $L$ | $\operatorname{SD}^\tau$ of minor axis | (v1.2) ● τ |
| `aspect_ratio` | – | $\operatorname{med}$(major / minor) | ● |
| `aspect_ratio_cv` | – | $\operatorname{SD}/\operatorname{mean}$ of major / minor | ● |
| `avg_AngleP` | deg | $\tfrac12$ circular mean of $\{2\gamma_i\}$ | (v1.2); axial, the macro averaged linearly |
| `std_AngleP` | deg | $\tfrac12\sqrt{-2\ln\bar R\{2\gamma_i\}}$ | (v1.2) ● |
| `avg_drift` | deg | $\operatorname{mean}\{\delta(\theta'_i, \bar\gamma_i) : M_i\}$ | (v1.2) ● $\theta'_i$ = travel direction in the convention of 2.5, $\bar\gamma_i$ = axial mean of $\gamma_i, \gamma_{i+1}$; range 0–90°; ≥ $n_{\min}$ moving steps |
| `std_drift` | deg | $\operatorname{SD}\{\delta(\theta'_i, \bar\gamma_i) : M_i\}$ | (v1.2) ● |
| `avg_Intnsty` | a.u. | $\operatorname{mean}^\tau$ of mean intensity | (v1.2) ● τ |
| `std_Intnsty` | a.u. | $\operatorname{SD}^\tau$ of mean intensity | (v1.2) ● τ |
| `avg_estZ` | 0–1 | $\operatorname{mean}_i z_i$, $z_i = (\sigma_i - \min\sigma)/(\max\sigma - \min\sigma)$ of the intensity-SD column within the track | (v1.2) ● a focus proxy, not a calibrated depth |
| `std_estZ` | 0–1 | $\operatorname{SD}_i z_i$ | (v1.2) ● |
| `rest_major` | $L$ | $\operatorname{med}\{\text{major}_i : S_i\}$ | ● resting frames, see below |
| `rest_minor` | $L$ | $\operatorname{med}\{\text{minor}_i : S_i\}$ | ● |
| `rest_area` | $L^2$ | $\operatorname{med}\{\text{area}_i : S_i\}$ | ● |
| `rest_aspect` | – | $\operatorname{med}\{\text{major}_i/\text{minor}_i : S_i\}$ | ● |
| `rest_intensity` | a.u. | $\operatorname{med}\{\text{intensity\_mean}_i : S_i\}$ | ● |
| `rest_intensity_sd` | a.u. | $\operatorname{med}\{\text{intensity\_std}_i : S_i\}$ | ● |

A *resting frame* is a detection $i$ that starts a still step ($S_i$). The `rest_*` metrics need at least 25 such frames. While moving, the segmented object is blurred and elongated by motion, so medians at rest describe the body itself.

### 3.14 Tracking quality

These metrics are not selected by default, because they describe the recording rather than the animal. Use them to filter tracks.

| Metric | Unit | Definition | Notes |
|---|---|---|---|
| `spike_fraction` | 0–1 | share of detections replaced by the despiker | |
| `gap_fraction` | 0–1 | $1 - \operatorname{mean}_i V_i$ | share of steps lost to gaps |
| `detected_fraction` | 0–1 | $n / (f^\text{rec}_\text{last} - f^\text{rec}_\text{first} + 1)$ | see 2.7 |
| `offwell_fraction` | 0–1 | $\operatorname{mean}_i [r_i > 1.3]$ | `arena = "wells"` only |

---

## 4. Why the defaults changed in 3.2

The v1.2 macro and SOMTrack 3.1 computed each metric over every frame-to-frame
step. For animals that are still most of the time, such as zebrafish larvae in
a well, this has three consequences.

1. **Trimming removed the movement.** The central-60 % trim keeps the 20th–80th percentile of the ranked values. When an animal moves in fewer than a fifth of its steps, every moving step lies above the 80th percentile. The trimmed "mean speed" is then the size of the detection jitter at rest, not a speed of swimming. Its SD and the halt statistics shrink in the same way. Trimming is now off, and the movement-based metrics separate the two regimes instead (`fraction_moving`, `distance_rate`, `speed_moving_mean`).
2. **A still frame had a direction.** $\operatorname{atan2}(0, 0) = 0$, so every frame without movement entered the heading statistics as "east", and the next real step as a turn from east. Headings and turns now exist only for moving steps.
3. **Gaps and flicker were treated as measured steps.** A step across missed detections was used as one step: its speed was the mean over the gap, its direction the straight line between the two detections, and it entered the turn, pause and bout statistics like any other step. A single wrong detection (A → B → A) produced two fast steps and two 180° turns. Both are now handled before any metric (2.2, 2.3).

The movement threshold is chosen from the data (2.4), because a fixed 1.5 px step does not transfer between magnifications. On larval recordings at about 0.1 mm per pixel and 12.5 fps, the turn-coherence rule gives 1 px. The signed means (`avg_acce`, `avg_angv`, `avg_angacc`) stay available. They are no longer in the Recommended set, because they are close to zero by construction.

## 5. Reproducing results from 3.1 and earlier

```python
from somtrack.config import TrackConfig
cfg = TrackConfig.legacy_defaults(pixel_size=..., frame_interval=...)
```

This setting switches trimming back on and despiking off. Steps are taken across gaps again, every step gets a heading, the Otsu threshold is used, and the body angle is taken as given. From the command line, use `--legacy-track`. The metrics added in 3.2 are still computed. Untick them to reproduce a 3.1 table column for column.

## 6. A compact set for animals that swim in bouts

For larvae or other animals that alternate bouts and pauses in a well, the following 41 metrics cover how much the animal swims, how it swims, where in the well it is, how its activity changes over the recording, and the resting body. They exclude the trimmed and signed v1.2 statistics.

* **Amount and speed:** `fraction_moving`, `bout_rate`, `mean_run_duration`, `halt_duration_median`, `distance_rate`, `speed_moving_mean`, `speed_moving_sd`, `bout_peak_speed_mean`, `bout_displacement_mean`, `accel_abs_mean`
* **Turning:** `turn_abs_mean`, `turn_sd`, `reorient_abs_mean`, `avg_meander`, `reorient_bias`, `bout_heading_R`, `avg_drift`, `radius_gyration`
* **Well position:** `edge_frac`, `edge_frac_moving`, `r_norm_mean`, `centre_entry_rate`, `well_coverage`
* **Over time:** `activity_late_early_log`, `activity_bin_cv`, `longest_rest`, `long_rest_frac`
* **Bout structure:** `ibi_median`, `ibi_cv`, `ibi_burstiness`, `bout_disp_p90`, `bout_peak_speed_p90`, `turn_frac`, `turn_chain_same`, `laterality_abs`
* **Resting body:** `rest_major`, `rest_minor`, `rest_area`, `rest_aspect`, `rest_intensity`, `rest_intensity_sd`

Settings used for larvae in wells: `arena="wells"`, `min_detected_fraction=0.5`, `coverage_cell=0.5` (mm). In addition, drop tracks with `offwell_fraction` > 0.05.

Several of these metrics are strongly correlated, for example `fraction_moving` with `longest_rest`. Keep the preprocessing step's collinearity pruning on, or interpret them as families.
