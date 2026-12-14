# 軌跡指標：定義與數學公式

*SOMTrack 3.2。英文版：[METRICS.md](METRICS.md)。*

本文件列出 SOMTrack 從座標表計算的每一項指標，以及計算前的資料清理步驟。程式碼在 `somtrack/cleaning.py` 與 `somtrack/metrics.py`。名稱、單位與一行說明以 `metrics.py` 的指標登錄表為準。`tests/test_metrics.py` 會檢查每個登錄的指標都寫在本文件中。

目錄

1. [符號](#1-符號)
2. [計算指標之前：資料清理與整段紀錄的設定](#2-計算指標之前資料清理與整段紀錄的設定)
3. [指標](#3-指標)
4. [3.2 為何改變預設值](#4-32-為何改變預設值)
5. [重現 3.1 及更早版本的結果](#5-重現-31-及更早版本的結果)
6. [適用於「一段一段游」的動物的精簡指標組](#6-適用於一段一段游的動物的精簡指標組)

---

## 1. 符號

| 符號 | 意義 |
|---|---|
| $i = 0,\dots,n-1$ | 一條軌跡依時間排序的偵測點 |
| $f_i,\ t_i$ | 偵測點 $i$ 的影格編號與時間（時間單位 $T$） |
| $\mathbf p_i = (x_i, y_i)$ | 經校正與去尖峰後的位置（長度單位 $L$） |
| 第 $i$ 步 | 從 $\mathbf p_i$ 到 $\mathbf p_{i+1}$ 的移動，$i = 0,\dots,n-2$ |
| $\Delta x_i,\ \Delta y_i,\ \Delta t_i$ | $x_{i+1}-x_i$、$y_{i+1}-y_i$、$t_{i+1}-t_i$ |
| $s_i$ | 步長 $\lVert \mathbf p_{i+1}-\mathbf p_i \rVert$ |
| $V_i$ | 第 $i$ 步為**有效步**：$1 \le f_{i+1}-f_i \le g$，$g$ = `max_step_frames`（預設 1） |
| $v_i$ | 速度 $s_i / \Delta t_i$，只對有效步定義 |
| $v^*$ | 移動門檻（速度），見 2.4 |
| $M_i$ | 第 $i$ 步為**移動步**：$V_i$ 且 $v_i > v^*$ |
| $S_i$ | 第 $i$ 步為**靜止步**：$V_i$ 且非 $M_i$ |
| $T_V$ | 有效時間 $\sum_{i: V_i} \Delta t_i$ |
| $\theta_i$ | 行進方向 $\operatorname{atan2}(\Delta y_i, \Delta x_i)$，只對移動步定義 |
| $\phi_i$ | 轉向角 $\operatorname{wrap}(\theta_{i+1}-\theta_i)$，兩步都有方向時才有定義；$\operatorname{wrap}$ 將角度換算到 $[-180°, 180°)$ |
| $\bar{\Delta t}_i$ | $(\Delta t_i + \Delta t_{i+1})/2$ |
| $a_i$ | 切向加速度 $(v_{i+1}-v_i)/\bar{\Delta t}_i$ |
| $\omega_i$ | 角速度 $\phi_i / \bar{\Delta t}_i$（度/$T$） |
| $\alpha_i,\ j_i$ | $(\omega_{i+1}-\omega_i)$ 與 $(a_{i+1}-a_i)$，各除以 $(\bar{\Delta t}_i+\bar{\Delta t}_{i+1})/2$ |
| 游動段 $b = 1,\dots,B$ | 連續移動步的最長區段，含第 $a_b,\dots,e_b-1$ 步，即點 $\mathbf p_{a_b},\dots,\mathbf p_{e_b}$ |
| $D_b$ | 游動段持續時間 $\sum_{i=a_b}^{e_b-1} \Delta t_i$ |
| $d_b$ | 游動段位移 $\lVert \mathbf p_{e_b} - \mathbf p_{a_b} \rVert$ |
| $\psi_b$ | 游動段方向 $\operatorname{atan2}(y_{e_b}-y_{a_b},\ x_{e_b}-x_{a_b})$ |
| $u_b$ | 游動段峰值速度 $\max_{a_b \le i < e_b} v_i$ |
| $\rho_b$ | 段間轉向 $\operatorname{wrap}(\psi_{b+1}-\psi_b)$ |
| 停頓 $k$ | 連續靜止步的最長區段；$P_k$ 為其持續時間 |
| $\gamma_i$ | 體軸角度（`angle` 欄位），為無方向的軸 |
| $n_{\min}$ | `min_events`（預設 5） |

統計量：

* $\operatorname{mean}$、$\operatorname{med}$、$\operatorname{P}_q$ 分別為平均、中位數與第 $q$ 百分位數（numpy 的線性內插）。
* $\operatorname{SD}$ 為母體標準差（除以 $N$）。用到*樣本標準差*（除以 $N-1$）的地方會特別註明。
* $\operatorname{mean}^\tau$、$\operatorname{SD}^\tau$ 預設就是一般的平均與標準差。開啟 `use_trimmed_stats` 時，只取排序後位於中央的 `trim_fraction`（$q$）比例的數值，也就是第 $\lfloor N(\tfrac12-\tfrac q2) \rfloor$ 到第 $\lfloor N(\tfrac12+\tfrac q2) \rfloor$ 個。只有表中標 **τ** 的指標受這個設定影響。
* 圓形統計：$\bar R\{\beta\} = \sqrt{\overline{\cos\beta}^{\,2} + \overline{\sin\beta}^{\,2}}$；圓形平均為 $\operatorname{atan2}(\overline{\sin\beta}, \overline{\cos\beta})$；圓形標準差為 $\sqrt{-2\ln \bar R}$。
* 軸向（無方向）角度，以度計：差值 $\delta(\alpha,\beta) = \min(d,\ 180°-d)$，其中 $d = (\alpha-\beta) \bmod 180°$，範圍 $[0°, 90°]$。兩個角度的軸向平均為 $\tfrac12 \operatorname{atan2}(\sin 2\alpha + \sin 2\beta,\ \cos 2\alpha + \cos 2\beta)$。
* 不滿足條件（例如「至少 $n_{\min}$ 次轉向」）的指標為 NaN，之後由前處理步驟補值或刪除。

---

## 2. 計算指標之前：資料清理與整段紀錄的設定

### 2.1 校正

未勾選「已是物理單位」時：$x = x_\text{px} \cdot$ `pixel_size`、$t = t_\text{raw} \cdot$ `frame_interval`、$f = \operatorname{round}(t_\text{raw})$。勾選時：$f = \operatorname{round}(t_\text{raw} / \texttt{frame\_interval})$。面積乘以 `pixel_size`$^2$；長軸、短軸與直徑乘以 `pixel_size`。各列依時間排序。

### 2.2 去尖峰（`despike`，預設開啟）

偵測有時會在某一幀跳到錯誤位置又立刻跳回，形成 A → B → A。令 $k$ 為偵測點 $i$ 之前最後一個*保留*的點。若影格 $f_k,\dots,f_{i+1}$ 連續，且

$$m_i = \min(\lVert\mathbf p_i-\mathbf p_k\rVert,\ \lVert\mathbf p_{i+1}-\mathbf p_i\rVert) > \epsilon
\quad\text{且}\quad
\lVert\mathbf p_{i+1}-\mathbf p_k\rVert < r\, m_i ,$$

則偵測點 $i$ 為尖峰。其中 $\epsilon$ = `spike_min_px` · `pixel_size`（預設 0.5 像素），$r$ = `spike_return_ratio`（預設 0.25）。尖峰的位置以前後保留點依影格編號做線性內插取代。

與「最後保留的點」而非「前一點」比較，才能處理交替跳動（A B A B A）：每個 B 都被移除，每個 A 都保留。

為什麼尖峰不是真的移動：偵測點在兩幀之內跳出去，又回到距原處不到四分之一跳距的位置。真實的位移若有這麼大，就需要相鄰兩幀出現方向相反、距離相同的兩步，那是偵測抖動的樣子，不是動物游泳的樣子。身體在原地彎曲也可能讓質心這樣跳動。移除這種尖峰不會損失位移，因為動物最後仍在原處；保留它反而會多出兩個假步與兩次約 180° 的轉向。

### 2.3 偵測缺口（`max_step_frames`，預設 1）

只有 $1 \le f_{i+1}-f_i \le g$ 的步才有效。$g = 1$ 時，跨越任何缺幀的那一步都無效：

* 缺口兩側的位置都**保留**，以位置計算的指標（迴轉半徑、凸包、孔內位置、MSD）都會用到它們。
* 軌跡**不切成兩段**，仍算一個樣本。
* 跨越缺口的那一步沒有步長、速度、方向或加速度，既不算移動也不算靜止，也不計入有效時間 $T_V$。
* 因此所有由連續步定義的量都在缺口處中斷：游動段、停頓、轉向、加速度、段間停頓與游動段間隔。對這些指標而言，等同於在缺口處把軌跡切開。
* 不會在缺口處做內插；去尖峰只處理連續三幀。
* 以時間延遲計算的指標（MSD、自相關時間）把數值放在影格格點上，所以跨越缺口的兩點以實際時間差比較。

$g = 0$ 會關閉這項檢查，即 3.1 的行為：跨越缺口的跳躍被當成一步，速度是缺口期間的平均，方向是兩個偵測點之間的直線，並和其他步一樣進入方向、轉向、停頓與游動段的統計。

### 2.4 移動門檻 $v^*$

依序套用第一條成立的規則：

1. `halt_speed_threshold` > 0：$v^*$ 即為該速度。
2. 關閉 `auto_halt_threshold`：$v^*$ = `halt_threshold_px` · `pixel_size` / $\Delta t_\text{frame}$，預設每幀 1.5 像素。
3. `auto_halt_method = "turn"`（預設）：**轉向一致性**門檻，由整個分析的所有軌跡計算（軌跡太多時均勻取樣 400 條）。對每一對連續有效步，取步長 $s_i$（像素）、下一步步長 $s_{i+1}$，以及不加限制的轉向角 $\lvert\operatorname{wrap}(\operatorname{atan2}_{i+1}-\operatorname{atan2}_i)\rvert$。步長區間 $(a_k, a_{k+1}]$ 的邊界為 0.3、0.5、0.75、1、1.25、1.5、2、3、5、10、∞ 像素：

   $$m_k = \operatorname{med}\{\text{轉向}_i : a_k < s_i \le a_{k+1},\ s_{i+1} > a_k\},\qquad N_k = \#\{i : a_k < s_i \le a_{k+1}\}。$$

   門檻步長 $s^* = a_{k^*}$，其中 $k^*$ 是第一個符合以下條件的區間：從它開始，每個更大的區間都滿足 $m_j < 45°$ 或 $N_j < 50$，且其中至少一個區間 $N_j \ge 50$。之後 $v^* = s^* \cdot$ `pixel_size` / $\Delta t_\text{frame}$。

   偵測抖動會讓方向反轉，轉向角集中在 180° 附近；真實移動會維持方向。轉向標準差為 20° 時，轉向角中位數約 15°；方向完全隨機時中位數為 90°。45° 正好介於「方向一致」與「隨機方向」之間。
4. `auto_halt_method = "otsu"`，或轉向法找不到門檻時：對有效步的 $\log_{10} v$ 直方圖（128 個區間）做 Otsu 二分，結果不超過速度中位數。
5. 兩種自動方法都失敗時，回到規則 2。

$\Delta t_\text{frame}$ 為 `frame_interval`；時間已校正時，則取有效步 $\Delta t$ 的中位數。判定移動的條件為 $v_i > v^*(1+10^{-9})$。質心常常剛好移動整數個像素，這個容許量讓這種步在任何單位下都落在一像素門檻的同一側。

門檻值與決定它的方法會放在 `FeatureDataset.track_settings` 中回傳；使用轉向法時，也一併回傳區間表 `turn_table`。

### 2.5 體軸角度的座標慣例（`body_angle_convention`，預設 "auto"）

影像座標的 $y$ 軸向下，但許多程式報告橢圓角度時以 $y$ 軸向上計算。"auto" 模式在明顯快速的步（$s_i > 2 s^*$）上，分別以兩種慣例計算行進方向與體軸的軸向夾角中位數：

* "same"：$\delta(\operatorname{atan2}(\Delta y, \Delta x),\ \bar\gamma_i)$
* "flip_y"：$\delta(\operatorname{atan2}(-\Delta y, \Delta x),\ \bar\gamma_i)$

其中 $\bar\gamma_i$ 為 $\gamma_i$ 與 $\gamma_{i+1}$ 的軸向平均。動物沿體軸方向游動，所以中位數較小的慣例勝出，兩個中位數都會回報。

### 2.6 孔盤（`arena = "wells"`）

每隻動物所在孔的中心 $\mathbf c$ 與半徑 $R$，由同一段紀錄（相同 `source`）的所有軌跡決定：

1. 每條軌跡的範圍：$e_x = \operatorname{P}_{99.5}(x) - \operatorname{P}_{0.5}(x)$，$e_y$ 同理，中點為 $\mathbf m$。
2. 若設定了 `well_diameter`，直徑 $D$ 就用它；否則取各軌跡 $\max(e_x, e_y)$ 的第 95 百分位數。$R = D/2$。
3. 若 $e_x \ge 0.8D$ 且 $e_y \ge 0.8D$，該軌跡為*可靠*軌跡，中心即為 $\mathbf m$。
4. 其餘軌跡改用由可靠軌跡中點建立的孔格：中點 $x$ 之間相距超過 $D/2$ 即分成不同的欄，$y$ 方向的列同理。孔距為各間距（先除以它相對最小間距的整數倍）的中位數。軌跡中位位置的每個座標，取 $0.6D$ 以內最近的欄或列；若沒有，就依孔距整數倍外推。這樣得到的孔格中心若距離軌跡中位位置不超過 $0.6D$ 就採用，否則用軌跡自己的中點。理由是靠壁休息的幼魚離自己的孔中心 $D/2$，而相鄰孔約在 $1.35D$ 之外。

特徵表的 `well_centre_source` 欄記錄每個孔中心由哪一條規則決定：`own extent`（第 3 步）、`lattice`（第 4 步），或 `own midpoint`（第 4 步找不到夠近的孔格中心）。處理紀錄會列出各有幾隻。`own midpoint` 的中心來自一條沒有走遍整個孔的路徑；如果動物一直待在某一側孔壁，這個中心就會落在那側孔壁附近，§3.12 的指標便從錯誤的點量起。請檢查這些動物，或將牠們排除。

令 $r_i = \lVert\mathbf p_i - \mathbf c\rVert / R$。$r_i > 1.3$ 的偵測點為*孔外*，表示偵測到的不是這個孔裡的這隻動物。

### 2.7 軌跡篩選

* `min_spots`：偵測點數少於此值的軌跡不計算。
* `min_detected_fraction`（預設 0）：$n / (f^\text{rec}_\text{last} - f^\text{rec}_\text{first} + 1)$ 低於此值的軌跡不計算。分母為同一段紀錄所有軌跡涵蓋的影格範圍。
* `drop_edge_margin`：先移除距影像邊緣這麼多像素以內的偵測點。

---

## 3. 指標

● = 「建議」預設勾選的指標，(v1.2) = ImageJ 巨集原有的指標，**τ** = 受 `use_trimmed_stats` 影響。單位中 $L$ 為 `length_unit`，$T$ 為 `time_unit`。

### 3.1 基本運動學

| 指標 | 單位 | 定義 | 說明 |
|---|---|---|---|
| `n_spots` | 點數 | $n$ | (v1.2) |
| `duration` | $T$ | $t_{n-1}-t_0$ | (v1.2)；包含缺口 |
| `avg_velocity` | $L/T$ | $\operatorname{mean}^\tau\{v_i : V_i\}$ | (v1.2) τ。把停頓、偵測抖動與真正的移動混在一起；`distance_rate` 與 `speed_moving_mean` 將兩者分開 |
| `std_velocity` | $L/T$ | $\operatorname{SD}^\tau\{v_i : V_i\}$ | (v1.2) τ |
| `avg_acce` | $L/T^2$ | $\operatorname{mean}^\tau\{a_i\}$ | (v1.2) τ。依定義接近 0：每次加速之後都有減速 |
| `std_acce` | $L/T^2$ | $\operatorname{SD}^\tau\{a_i\}$ | (v1.2) τ |
| `accum_distance` | $L$ | $\sum_{i:V_i} s_i$ | (v1.2)；隨軌跡長短而增加 |
| `distance_rate` | $L/T$ | $\sum_{i:M_i} s_i \,/\, T_V$ | ● $T$ 為秒時，乘以 60 即為每分鐘 |
| `speed_moving_mean` | $L/T$ | $\operatorname{mean}\{v_i : M_i\}$ | ● |
| `speed_moving_sd` | $L/T$ | 樣本 $\operatorname{SD}\{v_i : M_i\}$ | ● 至少 2 個移動步 |
| `accel_abs_mean` | $L/T^2$ | 對有定義的 $a_i$，$\operatorname{mean}\{\lvert a_i \rvert : M_i \lor M_{i+1}\}$ | ● 不帶正負號 |

### 3.2 角度與方向

行進方向與轉向角只取自移動步（`angles_from_moving_only`，預設開啟）。因此靜止步沒有方向；3.1 經由 $\operatorname{atan2}(0,0)$ 把它當成 0°。

| 指標 | 單位 | 定義 | 說明 |
|---|---|---|---|
| `avg_angv` | 度/$T$ | $\operatorname{mean}^\tau\{\omega_i\}$ | (v1.2) τ；除非繞圈，否則接近 0 |
| `std_angv` | 度/$T$ | $\operatorname{SD}^\tau\{\omega_i\}$ | (v1.2) τ；影格規則時等於 `turn_sd` / $\Delta t_\text{frame}$ |
| `avg_angacc` | 度/$T^2$ | $\operatorname{mean}^\tau\{\alpha_i\}$ | (v1.2) τ；需要連續三個移動步 |
| `std_angacc` | 度/$T^2$ | $\operatorname{SD}^\tau\{\alpha_i\}$ | (v1.2) τ |
| `avg_meander` | 度/$L$ | $\operatorname{mean}^\tau\{\lvert\phi_i\rvert / (s_i+s_{i+1})\}$ | (v1.2) ● τ；至少 $n_{\min}$ 次轉向 |
| `std_meander` | 度/$L$ | $\operatorname{SD}^\tau\{\lvert\phi_i\rvert / (s_i+s_{i+1})\}$ | (v1.2) ● τ |
| `mean_heading` | 度 | $\{\theta_i\}$ 的圓形平均 | 巨集以線性方式平均角度 |
| `heading_R` | 0–1 | $\bar R\{\theta_i\}$ | ● 1 = 始終朝同一方向 |
| `heading_circ_sd` | 度 | $\sqrt{-2\ln \bar R\{\theta_i\}}$ | ● |
| `rayleigh_p` | p | $R_N = N\bar R$，$p = \exp\!\big(\sqrt{1+4N+4(N^2-R_N^2)} - (1+2N)\big)$ | Zar 的近似式（式 27.4）；至少 3 個方向。3.3 以前誤以 $Z = N\bar R^2$ 代替 $R_N$，使 p 值偏大許多 |
| `turn_abs_mean` | 度 | $\operatorname{mean}\{\lvert\phi_i\rvert\}$ | ● 至少 $n_{\min}$ 次轉向 |
| `turn_sd` | 度 | 樣本 $\operatorname{SD}\{\phi_i\}$ | ● |
| `turn_bias` | 度 | $\{\phi_i\}$ 的圓形平均 | ● 影像 $y$ 軸向下時，正值 = 螢幕上順時針 |
| `turn_kurtosis` | – | $\operatorname{mean}\{(\phi_i-\bar\phi)^4\}/\operatorname{SD}^4 - 3$ | ● 至少 max($n_{\min}$, 4) 次轉向 |
| `turn_entropy` | 位元 | $-\sum_k p_k \log_2 p_k$，$p_k$ 為轉向角落在 $[-180°, 180°]$ 第 $k$ 個 20° 區間的比例 | ● |

### 3.3 游動段結構

游動段為連續移動步的最長區段，遇到缺口或靜止步即結束。

| 指標 | 單位 | 定義 | 說明 |
|---|---|---|---|
| `bout_displacement_mean` | $L$ | $\operatorname{mean}_b\, d_b$ | ● $B \ge 1$ |
| `bout_peak_speed_mean` | $L/T$ | $\operatorname{mean}_b\, u_b$ | ● $B \ge 1$ |
| `bout_disp_p90` | $L$ | $\operatorname{P}_{90}\{d_b\}$ | ● $B \ge n_{\min}$ |
| `bout_peak_speed_p90` | $L/T$ | $\operatorname{P}_{90}\{u_b\}$ | ● $B \ge n_{\min}$ |
| `ibi_median` | $T$ | $\operatorname{med}\, I$，$I = \{t_{a_{b+1}} - t_{a_b} : \text{所有 } a_b \le i < a_{b+1} \text{ 皆 } V_i\}$ | ● $\lvert I\rvert \ge \max(n_{\min}, 2)$；含缺口的間隔不計 |
| `ibi_cv` | – | 樣本 $\operatorname{SD}(I) / \operatorname{mean}(I)$ | ● |
| `ibi_burstiness` | −1..1 | $(\sigma_I-\mu_I)/(\sigma_I+\mu_I)$，$\sigma_I$ 為母體標準差 | ● > 0：游動成串出現；< 0：規律 |
| `reorient_abs_mean` | 度 | $\operatorname{mean}_b \lvert\rho_b\rvert$ | ● $B-1 \ge n_{\min}$；相鄰游動段（跨缺口亦計） |
| `reorient_bias` | −1..1 | $(N_+ - N_-)/(N_+ + N_-)$，$N_\pm = \#\{b : \rho_b \gtrless 0\}$ | ● 影像 $y$ 軸向下時，正值 = 螢幕上順時針 |
| `bout_heading_R` | 0–1 | $\bar R\{\psi_b\}$ | ● $B \ge n_{\min}$ |
| `turn_frac` | 0–1 | $\operatorname{mean}_j [\lvert\rho'_j\rvert > \theta_\text{turn}]$ | ● 見下方說明 |
| `turn_chain_same` | 0–1 | $\operatorname{mean}\{[\operatorname{sgn}\rho'_j = \operatorname{sgn}\rho'_{j+1}] : \text{兩者皆為轉向}\}$ | ● 至少 $n_{\min}$ 對轉向；0.5 = 沒有連續性 |
| `laterality_abs` | 0–1 | $\lvert N^\text{turn}_+ - N^\text{turn}_-\rvert / N^\text{turn}$ | ● 至少 $n_{\min}$ 次轉向；0 = 平衡 |

最後三項只使用**明顯位移的游動段**，即 $d_b \ge k\,s^*$ 者；$k$ = `real_bout_factor`（預設 2），$s^* = v^* \Delta t_\text{frame}$。$\rho'_j$ 為相鄰兩個此類游動段之間的轉向。$\lvert\rho'_j\rvert > \theta_\text{turn}$ 才算一次轉向，`turn_threshold_deg` 預設為 30°。位移只有一個門檻左右的游動段大多是偵測點來回跳，看起來像左右交替的轉向。至少需要 $n_{\min}$ 個 $\rho'$。

### 3.4 間歇性

| 指標 | 單位 | 定義 | 說明 |
|---|---|---|---|
| `avg_haltT` | $T$ | $\operatorname{mean}_k P_k$ | (v1.2)；與 `mean_pause_duration` 相同（沒有停頓時為 0） |
| `std_haltT` | $T$ | $\operatorname{SD}_k P_k$ | (v1.2) |
| `fraction_moving` | 0–1 | $\sum_{i:M_i}\Delta t_i \,/\, T_V$ | ● |
| `bout_rate` | $1/T$ | $B / T_V$ | ● $T$ 為秒時，乘以 60 即為每分鐘 |
| `stop_frequency` | $1/T$ | $\#\{i : M_i \land V_{i+1} \land \neg M_{i+1}\} / T_V$ | 幾乎等於 `bout_rate` |
| `mean_run_duration` | $T$ | $\operatorname{mean}_b D_b$ | ● 沒有游動段時為 NaN |
| `mean_pause_duration` | $T$ | $\operatorname{mean}_k P_k$ | 沒有停頓時為 0 |
| `halt_duration_median` | $T$ | $\operatorname{med}\{t_{a_{b+1}} - t_{e_b} : \text{所有 } e_b \le i < a_{b+1} \text{ 皆 } V_i\}$ | ● 只計*兩段游動之間*的停頓；被缺口打斷的不計 |
| `burstiness` | −1..1 | 游動段持續時間的 $(\sigma_D-\mu_D)/(\sigma_D+\mu_D)$ | ● $B > 2$（Goh & Barabási 2008） |
| `memory_coefficient` | −1..1 | $\operatorname{mean}[(D_b-\mu^{(1)})(D_{b+1}-\mu^{(2)})] / (\sigma^{(1)}\sigma^{(2)})$ | $B > 3$；$\mu^{(1)},\sigma^{(1)}$ 取自 $D_1..D_{B-1}$，$\mu^{(2)},\sigma^{(2)}$ 取自 $D_2..D_B$ |

### 3.5 活動的時間變化

$[t^\text{rec}_0, t^\text{rec}_1]$ 為整段紀錄（同一段紀錄的所有軌跡）的時間範圍。每一步歸屬於它的起始時間 $t_i$。$W$ = `activity_bin`（預設 60 $T$）。

| 指標 | 單位 | 定義 | 說明 |
|---|---|---|---|
| `activity_late_early_log` | ln | $\ln\dfrac{F_\text{後}+0.005}{F_\text{前}+0.005}$，$F_h = \sum_{i \in h, M_i}\Delta t_i / \sum_{i\in h, V_i}\Delta t_i$ | ● 以 $(t^\text{rec}_0+t^\text{rec}_1)/2$ 分為前後兩半；每半的有效時間須大於 $W$ |
| `activity_bin_cv` | – | 樣本 $\operatorname{SD}(r_w)/\operatorname{mean}(r_w)$，$r_w = \sum_{i \in w, M_i} s_i / \sum_{i\in w, V_i}\Delta t_i$ | ● 區間 $w = \lfloor (t_i - t^\text{rec}_0)/W \rfloor$，只用有效時間 ≥ $W/2$ 的區間；至少 5 個 |
| `longest_rest` | $T$ | $\max_k P_k$ | ● 沒有停頓時為 0 |
| `long_rest_frac` | 0–1 | $\sum_{k: P_k \ge L_\text{rest}} P_k \,/\, T_V$ | ● $L_\text{rest}$ = `long_rest_time`（預設 5 $T$） |

### 3.6 路徑幾何

| 指標 | 單位 | 定義 | 說明 |
|---|---|---|---|
| `net_displacement` | $L$ | $\lVert \mathbf p_{n-1} - \mathbf p_0 \rVert$ | ● |
| `straightness` | 0–1 | `net_displacement` / `accum_distance` | ● |
| `tortuosity` | – | `accum_distance` / `net_displacement` | |
| `sinuosity` | $L^{-1/2}$ | $1.18\,\sigma_\phi / \sqrt{\bar s_M}$ | ● $\sigma_\phi$：轉向角（弧度）的母體標準差；$\bar s_M$：移動步平均步長（Bovet & Benhamou 1988） |
| `radius_gyration` | $L$ | $\sqrt{\operatorname{mean}_i \lVert \mathbf p_i - \bar{\mathbf p} \rVert^2}$ | ● 所有位置 |
| `hull_area` | $L^2$ | $\{\mathbf p_i\}$ 凸包的面積 | ● |
| `hull_perimeter` | $L$ | 該凸包的周長 | |
| `exploration_ratio` | – | `hull_area` / $(\pi\,$`radius_gyration`$^2)$ | ● |
| `bbox_aspect` | – | $\sqrt{\lambda_1/\lambda_2}$，$\{\mathbf p_i\}$ 共變異矩陣的特徵值 | ● |
| `fractal_dimension` | – | $\log_{10} N \,/\, \big(\log_{10} N + \log_{10}(d_\text{max} / L_\text{path})\big)$ | ● Katz；$N$ 為有效步數，$L_\text{path}$ = `accum_distance`，$d_\text{max} = \max_i \lVert\mathbf p_i - \mathbf p_0\rVert$ |

### 3.7 擴散（MSD）

位置放在影格格點 $\mathbf p(f)$ 上，缺幀留空。時間延遲 $\ell$ 取 $\operatorname{round}(10^{u})$ 的相異值，$u$ 為從 0 到 $\log_{10}\ell_\text{max}$ 等距的 20 個值；$\ell_\text{max} = \max(3, \lfloor 0.25 F \rfloor)$，$F$ 為涵蓋的影格數：

$$\operatorname{MSD}(\ell) = \operatorname{mean}_f \lVert \mathbf p(f+\ell) - \mathbf p(f) \rVert^2 \quad\text{（兩端都有偵測的點對，至少 3 對）。}$$

以最小平方法擬合直線 $\ln\operatorname{MSD} = \alpha \ln(\ell\,\Delta t_\text{frame}) + c$，至少使用 4 個延遲；軌跡需 $n \ge 12$。

| 指標 | 單位 | 定義 | 說明 |
|---|---|---|---|
| `msd_alpha` | – | $\alpha$ | ● 1 布朗運動，> 1 超擴散，< 1 受限 |
| `msd_D` | $L^2/T^\alpha$ | $e^{c}/4$ | ● |
| `msd_r2` | – | 擬合的 $R^2$ | |

### 3.8 持續性與記憶

| 指標 | 單位 | 定義 | 說明 |
|---|---|---|---|
| `dir_autocorr_time` | $T$ | $C(\ell) = \operatorname{mean}_f \cos(\theta(f+\ell) - \theta(f))$ 第一次低於 $1/e$ 的延遲，在 $\ell-1$ 與 $\ell$ 之間線性內插（$C(0) = 1$），乘以 $\Delta t_\text{frame}$ | ● 方向放在影格格點上；每個延遲至少 10 對，否則為 NaN；始終未低於 $1/e$ 時為 $(n/2)\Delta t$ |
| `persistence_length` | $L$ | `dir_autocorr_time` × `speed_moving_mean` | ● |
| `vel_autocorr_time` | $T$ | 同上，改用 $\rho(\ell) = \operatorname{mean}_f [(v(f)-\bar v)(v(f+\ell)-\bar v)] / \operatorname{SD}(v)^2$ | |
| `speed_hurst` | – | 有效速度序列的 DFA-1 指數：$\ln F(w)$ 對 $\ln w$ 的斜率 | ● 視窗 $w$ 為 8 到 $N/4$ 之間對數等距的 12 個值；$F(w)$ 為減去平均後的累積序列，在不重疊視窗中做線性擬合後殘差的均方根；需 $N \ge 32$ |

### 3.9 速度分布

| 指標 | 單位 | 定義 | 說明 |
|---|---|---|---|
| `speed_max` | $L/T$ | $\operatorname{P}_{95}\{v_i : V_i\}$ | ● 不易受殘餘追蹤錯誤影響 |
| `speed_cv` | – | $\{v_i : V_i\}$ 的 $\operatorname{SD}/\operatorname{mean}$ | ● |
| `speed_skew` | – | $\operatorname{mean}\{((v_i-\bar v)/\operatorname{SD})^3\}$ | |
| `accel_rms` | $L/T^2$ | $\sqrt{\operatorname{mean}\{a_i^2\}}$ | ● |
| `jerk_rms` | $L/T^3$ | $\sqrt{\operatorname{mean}\{j_i^2\}}$ | ● |

### 3.10 振盪與生物物理

頻譜指標使用週期圖：先減去平均並套用 Hann 視窗，$P(f) = \lvert\operatorname{FFT}\rvert^2$，去掉零頻率，取樣率為 $1/\Delta t_\text{frame}$，至少 16 個數值。轉向序列中，兩個有效步之間沒有轉向時 $\omega_i$ 設為 0（靜止的動物不轉向）；跨越缺口的點對不使用。

| 指標 | 單位 | 定義 | 說明 |
|---|---|---|---|
| `beat_frequency` | $1/T$ | $f^* = \arg\max_f P_\omega(f)$ | ● |
| `beat_power_ratio` | 0–1 | $P_\omega(f^*) / \sum_f P_\omega(f)$ | ● |
| `speed_dominant_freq` | $1/T$ | 有效速度的 $\arg\max_f P_v(f)$ | |
| `lateral_amplitude` | $L$ | $A = \sqrt{\operatorname{mean}_i \lVert \mathbf p_i - \tilde{\mathbf p}_i \rVert^2}$，$\tilde{\mathbf p}$ 為 $w = \max(5, \min(\lfloor n/3\rfloor, 31))$ 點（取奇數）的移動平均 | ● |
| `strouhal` | – | $f^* \cdot 2A / U$，$U$ = `speed_moving_mean` | ● |
| `reynolds` | – | $\rho_w U \ell_b / \mu_w$，25 °C 的水（$\rho_w$ = 997 kg m⁻³，$\mu_w$ = 8.9·10⁻⁴ Pa s） | ● $\ell_b$ 為長軸或直徑的中位數；長度依 `length_unit` 換算為公尺 |
| `speed_bodylengths` | 體長/$T$ | $U / \ell_b$ | ● |

### 3.11 位置

| 指標 | 單位 | 定義 | 說明 |
|---|---|---|---|
| `avg_X` | $L$ | $\operatorname{mean}_i (x_i - \min x)$ | (v1.2) |
| `avg_Y` | $L$ | $\operatorname{mean}_i (y_i - \min y)$ | (v1.2) |
| `XYdispersion` | $L$ | $\sqrt{\operatorname{SD}(x)\operatorname{SD}(y)}$ | (v1.2) ● |

### 3.12 孔內位置（`arena = "wells"`）

$r_i = \lVert \mathbf p_i - \mathbf c\rVert / R$（見 2.6）。$r_i \le 1.3$ 的偵測點為*孔內*。中央圓盤 $r < 0.5$ 占孔面積的四分之一。

**靠壁區。** $r_i > \rho$ 的位置算是靠壁。預設 $\rho = 1/\sqrt2 \approx 0.707$，即占孔面積一半的外環。設定 `edge_width` $w > 0$ 時，改用固定寬度的外環，從可達半徑向內量：$\rho = \max(0,\ 1 - w/R)$。$w$ 以長度單位表示（`edge_width_unit = "length"`），或 $w$ = `edge_width` × `body_length`（`edge_width_unit = "body"`）。$R$ 是動物中心點所及的半徑（2.6），不是孔底的半徑，所以 $w$ 是從中心點停下的地方量起，不是從孔壁本身。

為何用固定寬度：野生型斑馬魚幼魚的移動步在孔壁附近會轉為沿壁方向（以下方的虛無模型為基準的沿壁偏向），這個作用從可達半徑向內延伸約一個體長；16 mm 孔（$R \approx 1.9$ 個體長）與 35 mm 孔（$R \approx 3.5$–3.9 個體長）都是如此。以 $R$ 的比例表示，同一個區域在兩種孔分別是 0.10–0.54，因此沒有一個半徑比例能同時描述兩種孔的「靠壁」。

**機率水準**（`edge_null` = $n > 0$）。面積各半的外環並不表示機率水準是 0.5：以直線 bout 游動、不理會孔壁的動物，仍會聚集在孔壁。因此每隻動物都與自己的 $n$ 個複本比較。複本從動物的起點出發、走同樣的步，但每個 bout（連續的移動步 $M_i$）各轉一個角度 $\phi \sim U(0, 2\pi)$；bout 的長度、時間與彎曲都保留，只失去相對於孔壁的方向。靜止步、低於移動門檻的抖動與偵測缺口，複本都停在原地。會讓複本超過 $r = 1$ 的一步，停在孔壁上（`edge_null_wall = "slide"`），或反射回來，$r \to 2 - r$（`"reflect"`）。隨機角度的亂數種子由 `edge_null_seed` 與軌跡 uid 的 CRC32 組成，所以結果可以重現，也不受軌跡順序影響。

| 指標 | 單位 | 定義 | 說明 |
|---|---|---|---|
| `edge_frac` | 0–1 | $\operatorname{mean}\{[r_i > \rho] : \text{孔內}\}$ | ● 趨壁性；未設定 `edge_width` 時 $\rho = 1/\sqrt2$ |
| `edge_frac_moving` | 0–1 | $\operatorname{mean}\{[(r_i+r_{i+1})/2 > \rho] : M_i,\ \text{兩端皆在孔內}\}$ | ● 至少 $n_{\min}$ 步 |
| `edge_frac_null` | 0–1 | $\frac1n \sum_{j=1}^{n} \operatorname{mean}\{[r^{(j)}_i > \rho] : \text{孔內}\}$，$r^{(j)}$ 為複本 $j$ 的徑向位置 | `edge_null` > 0；計入的幀為動物本身在孔內的幀 |
| `edge_frac_excess` | −1–1 | `edge_frac` − `edge_frac_null` | `edge_null` > 0；> 0 表示比動物自己的游動方式多花時間靠壁 |
| `r_norm_mean` | 0–1 | $\operatorname{mean}\{r_i : \text{孔內}\}$ | ● |
| `centre_entry_rate` | $1/T$ | $\#\{i : V_i,\ \neg C_i,\ C_{i+1}\} / T_V$，$C_i$：$r_i < 0.5$ 且在孔內 | ● $T$ 為秒時，乘以 60 即為每分鐘 |
| `well_coverage` | 0–1 | （格子中心位於 $R$ 以內、且有 $r_i \le 1$ 的 $\mathbf p_i$ 落入的格子數）/（格子中心位於 $R$ 以內的格子數） | ● 邊長為 `coverage_cell`（預設 $D/16$）的正方格，以 $\mathbf c$ 為原點；中心位於 $R$ 以外的邊緣格子不計入，因此數值不會超過 1 |

### 3.13 形態與亮度

這些指標需要對應的欄位：`area`、`major`、`minor`、`angle`、`intensity_mean` 或 `intensity_std`。

| 指標 | 單位 | 定義 | 說明 |
|---|---|---|---|
| `avg_Area` | $L^2$ | 所有偵測點面積的 $\operatorname{mean}^\tau$ | (v1.2) ● τ |
| `std_Area` | $L^2$ | 面積的 $\operatorname{SD}^\tau$ | (v1.2) ● τ |
| `avg_Major` | $L$ | 長軸的 $\operatorname{mean}^\tau$ | (v1.2) ● τ |
| `std_Major` | $L$ | 長軸的 $\operatorname{SD}^\tau$ | (v1.2) ● τ |
| `avg_Minor` | $L$ | 短軸的 $\operatorname{mean}^\tau$ | (v1.2) ● τ |
| `std_Minor` | $L$ | 短軸的 $\operatorname{SD}^\tau$ | (v1.2) ● τ |
| `aspect_ratio` | – | $\operatorname{med}$(長軸 / 短軸) | ● |
| `aspect_ratio_cv` | – | 長軸 / 短軸的 $\operatorname{SD}/\operatorname{mean}$ | ● |
| `avg_AngleP` | 度 | $\{2\gamma_i\}$ 圓形平均的 $\tfrac12$ | (v1.2)；軸向平均，巨集以線性方式平均 |
| `std_AngleP` | 度 | $\tfrac12\sqrt{-2\ln\bar R\{2\gamma_i\}}$ | (v1.2) ● |
| `avg_drift` | 度 | $\operatorname{mean}\{\delta(\theta'_i, \bar\gamma_i) : M_i\}$ | (v1.2) ● $\theta'_i$ 為依 2.5 慣例的行進方向，$\bar\gamma_i$ 為 $\gamma_i, \gamma_{i+1}$ 的軸向平均；範圍 0–90°；至少 $n_{\min}$ 個移動步 |
| `std_drift` | 度 | $\operatorname{SD}\{\delta(\theta'_i, \bar\gamma_i) : M_i\}$ | (v1.2) ● |
| `avg_Intnsty` | a.u. | 平均亮度的 $\operatorname{mean}^\tau$ | (v1.2) ● τ |
| `std_Intnsty` | a.u. | 平均亮度的 $\operatorname{SD}^\tau$ | (v1.2) ● τ |
| `avg_estZ` | 0–1 | $\operatorname{mean}_i z_i$，$z_i = (\sigma_i - \min\sigma)/(\max\sigma - \min\sigma)$，$\sigma$ 為軌跡內的亮度標準差欄位 | (v1.2) ● 對焦程度的代理指標，不是校正過的深度 |
| `std_estZ` | 0–1 | $\operatorname{SD}_i z_i$ | (v1.2) ● |
| `rest_major` | $L$ | $\operatorname{med}\{\text{長軸}_i : S_i\}$ | ● 靜止影格，見下方說明 |
| `rest_minor` | $L$ | $\operatorname{med}\{\text{短軸}_i : S_i\}$ | ● |
| `rest_area` | $L^2$ | $\operatorname{med}\{\text{面積}_i : S_i\}$ | ● |
| `rest_aspect` | – | $\operatorname{med}\{\text{長軸}_i/\text{短軸}_i : S_i\}$ | ● |
| `rest_intensity` | a.u. | $\operatorname{med}\{\text{intensity\_mean}_i : S_i\}$ | ● |
| `rest_intensity_sd` | a.u. | $\operatorname{med}\{\text{intensity\_std}_i : S_i\}$ | ● |

*靜止影格*是作為靜止步起點的偵測點 $i$（$S_i$）。`rest_*` 指標至少需要 25 個靜止影格。移動時分割出的物件會因動態模糊而拉長，所以靜止時的中位數才代表身體本身。

### 3.14 追蹤品質

這些指標描述的是紀錄品質而非動物本身，所以預設不勾選。請用來篩選軌跡。

| 指標 | 單位 | 定義 | 說明 |
|---|---|---|---|
| `spike_fraction` | 0–1 | 被去尖峰取代的偵測點比例 | |
| `gap_fraction` | 0–1 | $1 - \operatorname{mean}_i V_i$ | 因缺口而失去的步的比例 |
| `detected_fraction` | 0–1 | $n / (f^\text{rec}_\text{last} - f^\text{rec}_\text{first} + 1)$ | 見 2.7 |
| `offwell_fraction` | 0–1 | $\operatorname{mean}_i [r_i > 1.3]$ | 僅限 `arena = "wells"` |

---

## 4. 3.2 為何改變預設值

v1.2 巨集與 SOMTrack 3.1 以每一個影格之間的步計算每項指標。對大部分時間靜止的動物（例如孔盤中的斑馬魚幼魚），這會造成三個問題。

1. **截尾把移動截掉了。** 中央 60% 截尾只保留排序後第 20 到第 80 百分位數的數值。動物移動的步若不到五分之一，所有移動步都在第 80 百分位數以上，截尾後的「平均速度」就只是靜止時偵測抖動的大小，不是游泳速度。標準差與停頓統計也以同樣方式被壓縮。現在預設不截尾，改用以移動判定區分兩種狀態的指標（`fraction_moving`、`distance_rate`、`speed_moving_mean`）。
2. **靜止的影格也有方向。** $\operatorname{atan2}(0, 0) = 0$，所以每個沒有移動的影格都以「朝東」的方向進入方向統計，下一個真正的移動步也被算成從東方轉過去的轉向。現在只有移動步才有方向與轉向角。
3. **缺口與抖動被當成量到的步。** 跨越漏偵測影格的那一步被當成一步：速度是缺口期間的平均，方向是兩個偵測點之間的直線，並和其他步一樣進入轉向、停頓與游動段的統計。一次錯誤偵測（A → B → A）會產生兩步快速移動與兩次 180° 轉向。現在兩者都在計算指標前處理（2.2、2.3）。

移動門檻改由資料決定（2.4），因為固定 1.5 像素的步長無法在不同放大倍率間通用。在約每像素 0.1 mm、12.5 fps 的幼魚紀錄上，轉向一致性規則得到 1 像素。帶正負號的平均（`avg_acce`、`avg_angv`、`avg_angacc`）仍可選用，但依定義接近零，所以不再列入「建議」組合。

## 5. 重現 3.1 及更早版本的結果

```python
from somtrack.config import TrackConfig
cfg = TrackConfig.legacy_defaults(pixel_size=..., frame_interval=...)
```

這個設定會重新開啟截尾、關閉去尖峰。步會再次跨越缺口計算，每一步都有方向，使用 Otsu 門檻，並直接採用體軸角度。命令列請用 `--legacy-track`。3.2 新增的指標仍會計算；要逐欄重現 3.1 的表格，請取消勾選它們。

## 6. 適用於「一段一段游」的動物的精簡指標組

對於在孔中游動段與停頓交替的幼魚或其他動物，以下 41 項指標涵蓋游多少、怎麼游、在孔中的位置、活動隨紀錄時間的變化，以及靜止時的身體。它們不包含截尾與帶正負號的 v1.2 統計量。

* **活動量與速度：** `fraction_moving`、`bout_rate`、`mean_run_duration`、`halt_duration_median`、`distance_rate`、`speed_moving_mean`、`speed_moving_sd`、`bout_peak_speed_mean`、`bout_displacement_mean`、`accel_abs_mean`
* **轉向：** `turn_abs_mean`、`turn_sd`、`reorient_abs_mean`、`avg_meander`、`reorient_bias`、`bout_heading_R`、`avg_drift`、`radius_gyration`
* **孔內位置：** `edge_frac`、`edge_frac_moving`、`r_norm_mean`、`centre_entry_rate`、`well_coverage`
* **時間變化：** `activity_late_early_log`、`activity_bin_cv`、`longest_rest`、`long_rest_frac`
* **游動段結構：** `ibi_median`、`ibi_cv`、`ibi_burstiness`、`bout_disp_p90`、`bout_peak_speed_p90`、`turn_frac`、`turn_chain_same`、`laterality_abs`
* **靜止時的身體：** `rest_major`、`rest_minor`、`rest_area`、`rest_aspect`、`rest_intensity`、`rest_intensity_sd`

用於孔盤幼魚的設定：`arena="wells"`、`min_detected_fraction=0.5`、`coverage_cell=0.5`（mm）。此外，請排除 `offwell_fraction` > 0.05 的軌跡。

其中幾項彼此高度相關，例如 `fraction_moving` 與 `longest_rest`。請保留前處理的共線性篩除，或以指標家族解讀。
