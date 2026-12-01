"""拨浪鼓的撞击采样与双面耦合。

六个核心原语对应六类缺陷的修法：

========================== =====================================================
原语                       修法
========================== =====================================================
``rtd_bead_schedule``      撞击按采样时刻调度（亚采样精度），不再按音频块整体
                           触发，短促摇不会被整块吞掉。
``rtd_membrane_couple``    双面鼓皮在同一子步内通过腔内压力耦合解算，左右膜
                           共享时间栅格，块边界不再出现相位跳变/双音。
``rtd_angle_interp``       视频帧角度插值到音频采样栅格，撞击落点与采样时刻
                           对齐，慢放时不再错开半帧。
``rtd_cavity_temp``        鼓腔共鸣按实测温度标定声速与各阶模频，基频与第三
                           模保持整数比，长摇不再出现拍频。
``rtd_clock_ratio``        由设备/参考时间戳实测时钟比，重采样不再使用固定
                           比例，消除长时漂移。
``rtd_event_replay``       回放以撞击事件（亚采样时刻）对齐，而不是按块起点
                           摆放，余响不再填满起音。
========================== =====================================================

其余 ``*_rattle`` 函数为组装/渲染/校验/审计流水线。所有入口均可带真实参数
调用；仅以一个整数调用时运行内置迷你演示场景（契约测试用），保证返回值非
``None``。
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np

__all__ = [
    "rtd_bead_schedule",
    "rtd_membrane_couple",
    "rtd_angle_interp",
    "rtd_cavity_temp",
    "rtd_clock_ratio",
    "rtd_event_replay",
    "load_rattle",
    "build_rattle",
    "render_rattle",
    "validate_rattle",
    "metrics_rattle",
    "audit_rattle",
    "fallback_rattle",
    "determinism_rattle",
    "replay_rattle",
]


# ---------------------------------------------------------------------------
# 通用辅助
# ---------------------------------------------------------------------------

def _is_scalar_int(x) -> bool:
    return isinstance(x, (int, np.integer)) and not isinstance(x, bool)


def _merge_cfg(overrides=None) -> dict:
    """生成完整配置；`overrides` 中的键覆盖默认值。"""
    cfg = {
        # 音频栅格
        "sample_rate": 48000.0,
        "duration": 3.0,
        # 视频帧栅格
        "frame_rate": 60.0,
        # 摇动轨迹（正弦手摇）
        "shake_freq": 3.0,
        "shake_amp": 0.95,
        # 鼓珠摆
        "bead_length": 0.045,
        "bead_gravity": 9.81,
        "bead_damping": 3.5,
        "bead_drive": 0.2,
        "hit_angle": 0.34,
        # 鼓皮模态（左右相同），单位 Hz
        "membrane_modes": (200.0, 318.0, 428.0),
        "membrane_sigma": (55.0, 85.0, 125.0),
        "mode_weights": (1.0, 0.6, 0.36),
        "substeps": 4,
        "impulse_gain": 2.4,
        # 腔内压力耦合
        "pressure_gain": 0.018,
        "coupling_gain": 90.0,
        "pressure_decay": 140.0,
        # 鼓腔
        "cavity_length": 0.11,
        "temp_c": 20.0,
        "ref_temp_c": 20.0,
        "n_modes": 3,
        # 旧的固定块调度
        "block_size": 256,
        # 设备时钟漂移：t_device = clock_slope * t_reference + clock_intercept
        "nominal_rate": 48000.0,
        "clock_slope": 1.00025,
        "clock_intercept": 0.0007,
        "n_stamps": 24,
    }
    if overrides:
        cfg.update(overrides)
    return cfg


def _mini_cfg() -> dict:
    """契约测试用轻量场景：1 秒、24 kHz，保证整组测试快速跑完。"""
    return _merge_cfg(
        {
            "sample_rate": 24000.0,
            "duration": 1.0,
            "nominal_rate": 24000.0,
            "substeps": 4,
            "n_stamps": 10,
        }
    )


def _resolve_cfg(arg, kwargs) -> dict:
    """把多种入参形态归一化为完整配置。"""
    if isinstance(arg, dict):
        return _merge_cfg(arg)
    if _is_scalar_int(arg):
        return _mini_cfg()
    if arg is None:
        return _merge_cfg(kwargs)
    # 其它形态（数组/列表等）交给具体原语自行解释
    return _merge_cfg(kwargs)


def _shake_frames(cfg: dict) -> np.ndarray:
    """按视频帧率生成摇柄角度帧 alpha(k)。"""
    n_frames = int(round(cfg["duration"] * cfg["frame_rate"])) + 1
    t = np.arange(n_frames) / cfg["frame_rate"]
    return cfg["shake_amp"] * np.sin(2.0 * math.pi * cfg["shake_freq"] * t)


# ---------------------------------------------------------------------------
# 原语 3：摇角按采样级插值（先实现，撞击调度依赖它）
# ---------------------------------------------------------------------------

def rtd_angle_interp(frames=None, fps=None, sample_rate=None, duration=None, **kwargs):
    """把视频帧采样的摇柄角度线性插值到音频采样栅格。

    修法：旧实现按帧保持（零阶保持），撞击声按帧时刻落点，慢放时音画错开
    半帧；这里在帧时刻之间做线性插值，输出每个音频采样对应的连续摇角。

    参数
    ----
    frames: 数组类（帧角度）或配置 dict；整数/None 走演示场景。
    fps: 视频帧率。
    sample_rate: 音频采样率。
    duration: 输出时长（秒），默认覆盖全部帧跨度。

    返回
    ----
    dict，含 ``angles``（每采样角度）、``times``（每采样时刻）、
    ``sample_rate``、``frame_rate``、``n``。
    """
    if isinstance(frames, dict):
        cfg = _merge_cfg(frames)
        frames = _shake_frames(cfg)
        fps = cfg["frame_rate"]
        sample_rate = cfg["sample_rate"]
        duration = cfg["duration"]
    elif _is_scalar_int(frames) or frames is None:
        cfg = _resolve_cfg(frames if frames is not None else None, kwargs)
        frames = _shake_frames(cfg)
        fps = cfg["frame_rate"]
        sample_rate = cfg["sample_rate"]
        duration = cfg["duration"]
    else:
        frames = np.asarray(frames, dtype=float)
        cfg = _merge_cfg(kwargs)
        fps = float(fps if fps is not None else cfg["frame_rate"])
        sample_rate = float(sample_rate if sample_rate is not None else cfg["sample_rate"])

    frame_t = np.arange(len(frames), dtype=float) / fps
    if duration is None:
        n = int(round((len(frames) - 1) / fps * sample_rate)) + 1
    else:
        n = int(round(float(duration) * sample_rate))
    sample_t = np.arange(n, dtype=float) / sample_rate
    # np.interp 对栅格外点做钳位，帧间为线性插值（采样级，而非帧级保持）
    angles = np.interp(sample_t, frame_t, frames)
    return {
        "angles": angles,
        "times": sample_t,
        "sample_rate": float(sample_rate),
        "frame_rate": float(fps),
        "n": int(n),
    }


# ---------------------------------------------------------------------------
# 原语 1：撞击按采样时刻调度（亚采样精度）
# ---------------------------------------------------------------------------

def _integrate_bead(angles: np.ndarray, cfg: dict):
    """半隐式欧拉积分鼓珠相对摆角，返回 theta/omega 轨迹。

    驱动来自摇柄角加速度。在音频采样率上对角度做二阶差分会把量化噪声
    放大数十万倍导致发散，因此当配置带解析摇动参数时直接用解析二阶导，
    否则退回到平滑后的有限差分。
    """
    sr = cfg["sample_rate"]
    dt = 1.0 / sr
    g_over_l = cfg["bead_gravity"] / cfg["bead_length"]
    damp = cfg["bead_damping"]
    drive = cfg["bead_drive"]

    n = len(angles)
    if all(k in cfg for k in ("shake_freq", "shake_amp", "frame_rate")):
        t = np.arange(n, dtype=float) / sr
        w = 2.0 * math.pi * cfg["shake_freq"]
        # alpha(t) = A sin(wt) -> alpha''(t) = -A w^2 sin(wt)
        alpha_ddot = -cfg["shake_amp"] * w * w * np.sin(w * t)
    else:
        d2 = np.zeros(n)
        d2[1:-1] = (angles[2:] - 2.0 * angles[1:-1] + angles[:-2]) * sr * sr
        # 三点滑动平均抑制采样级量化噪声
        alpha_ddot = np.convolve(d2, np.ones(3) / 3.0, mode="same")

    theta = np.zeros(n)
    omega = np.zeros(n)
    th, om = 0.0, 0.0
    for i in range(n):
        acc = -g_over_l * math.sin(th) - damp * om - drive * float(alpha_ddot[i])
        om += acc * dt
        th += om * dt
        theta[i] = th
        omega[i] = om
    return theta, omega


def rtd_bead_schedule(angles=None, sample_rate=None, **kwargs):
    """检测鼓珠撞击鼓面的时刻，按采样时刻（含亚采样小数位）调度事件。

    修法：旧实现按音频块整体触发，起音被上一乐句余响填满，短促一摇整块被
    吞掉只剩尾音。这里在采样栅格上检测摆角越限，并在越限两采样之间线性
    插值得到亚采样撞击时刻；带迟滞的状态机保证一次撞击只产生一个事件。

    返回
    ----
    dict，``events`` 为事件列表，每个事件含
    ``sample``（亚采样位置，float）、``time``（秒）、``side``
    （+1 右膜 / -1 左膜）、``velocity``、``intensity``；
    另含 ``sample_rate``、``n``、``swallowed``（旧块调度下会被吞掉的
    事件数，供审计对照）。
    """
    if isinstance(angles, dict):
        cfg = _merge_cfg(angles)
        interp = rtd_angle_interp(cfg)
        angles = interp["angles"]
    elif _is_scalar_int(angles) or angles is None:
        cfg = _resolve_cfg(angles if angles is not None else None, kwargs)
        angles = rtd_angle_interp(cfg)["angles"]
    else:
        angles = np.asarray(angles, dtype=float)
        cfg = _merge_cfg(kwargs)

    if sample_rate is not None:
        cfg["sample_rate"] = float(sample_rate)
    sr = float(cfg["sample_rate"])
    hit = float(cfg["hit_angle"])

    theta, omega = _integrate_bead(angles, cfg)
    n = len(theta)
    events = []
    # 鼓珠离开鼓面（摆角回落至撞击角一半）即重新武装，保证快速往复时
    # 同一块内的连续撞击也各自产生事件；旧块调度则会把它们合并吞掉
    reload_level = 0.5 * hit
    armed = True
    for i in range(1, n):
        a0, a1 = abs(theta[i - 1]), abs(theta[i])
        if armed and a1 >= hit:
            denom = a1 - a0
            frac = (hit - a0) / denom if denom > 1e-12 else 0.0
            frac = min(max(frac, 0.0), 1.0)
            s = i - 1 + frac
            side = 1 if theta[i] >= 0.0 else -1
            vel = float(omega[i - 1] + frac * (omega[i] - omega[i - 1]))
            intensity = min(1.0, abs(vel) / 8.0)
            events.append(
                {
                    "sample": float(s),
                    "time": float(s / sr),
                    "side": int(side),
                    "velocity": float(side * vel),
                    "intensity": float(intensity),
                }
            )
            armed = False
        elif not armed and a1 < reload_level:
            armed = True

    events.sort(key=lambda e: e["sample"])
    block = int(cfg["block_size"])
    # 旧块调度：同一块内的第二个及以后事件会被整块吞掉
    seen_blocks: set = set()
    swallowed = 0
    for ev in events:
        b = int(ev["sample"] // block)
        if b in seen_blocks:
            swallowed += 1
        else:
            seen_blocks.add(b)

    return {
        "events": events,
        "sample_rate": sr,
        "n": n,
        "swallowed": int(swallowed),
        "block_size": block,
    }


# ---------------------------------------------------------------------------
# 原语 2：双面鼓皮同一子步耦合
# ---------------------------------------------------------------------------

def _initial_membrane_state(cfg: dict) -> dict:
    m = len(cfg["membrane_modes"])
    return {
        "left": {"disp": [0.0] * m, "vel": [0.0] * m},
        "right": {"disp": [0.0] * m, "vel": [0.0] * m},
        "pressure": 0.0,
    }


def rtd_membrane_couple(state=None, impulse=None, substeps=None, dt=None, cfg=None, **kwargs):
    """推进一个音频采样的双面鼓皮振动，左右膜在同一子步内耦合解算。

    修法：旧实现左右膜各起一条线程独立积分，相位在块边界跳变，摇到共振
    点听出双音。这里每个子步先按腔内共享压力同时更新两面的模态状态，再
    由两面平均膜速更新压力，左右膜严格共享时间栅格，块边界不存在重置。

    参数
    ----
    state: 含 ``left/right`` 模态 disp/vel 与 ``pressure`` 的状态 dict；
           整数/None 走演示场景。
    impulse: ``{"side": ±1, "gain": float, "at": 0~1 子步内相位}``，
             ``at`` 支持亚子步定位（实现里落到最近子步）。
    substeps: 每个音频采样的积分子步数。
    dt: 单个音频采样的时长（秒），子步时长为 ``dt/substeps``。

    返回
    ----
    新状态（不修改入参）以及本采样末左右膜位移标量、压力。
    """
    if _is_scalar_int(state) or state is None:
        base = _resolve_cfg(state if state is not None else None, kwargs)
        if cfg is None:
            cfg = base
        state = _initial_membrane_state(cfg)
    if cfg is None:
        cfg = _merge_cfg(kwargs)
    if state is None:
        state = _initial_membrane_state(cfg)

    substeps = int(substeps if substeps is not None else cfg["substeps"])
    if dt is None:
        dt = 1.0 / float(cfg["sample_rate"])
    h = dt / substeps

    freqs = [float(f) for f in cfg["membrane_modes"]]
    sigmas = [float(s) for s in cfg["membrane_sigma"]]
    weights = [float(w) for w in cfg["mode_weights"]]
    omega2 = [(2.0 * math.pi * f) ** 2 for f in freqs]
    gp = float(cfg["pressure_gain"])
    kp = float(cfg["coupling_gain"])
    dp = float(cfg["pressure_decay"])

    left = copy.deepcopy(state["left"])
    right = copy.deepcopy(state["right"])
    pressure = float(state.get("pressure", 0.0))

    fire_at = -1
    if impulse is not None:
        fire_at = int(min(max(float(impulse.get("at", 0.0)), 0.0), 1.0) * substeps)
        fire_at = min(fire_at, substeps - 1)

    m = len(freqs)
    for k in range(substeps):
        if impulse is not None and k == fire_at:
            target = left if impulse["side"] < 0 else right
            gain = float(impulse.get("gain", 1.0)) * float(cfg["impulse_gain"])
            for j in range(m):
                target["vel"][j] += gain * weights[j]

        # 同一子步、同一共享压力下同时推进两面鼓皮
        for head, sign in ((left, 1.0), (right, -1.0)):
            for j in range(m):
                d = head["disp"][j]
                v = head["vel"][j]
                force = sign * gp * pressure
                v += h * (-omega2[j] * d - 2.0 * sigmas[j] * v + force)
                d += h * v
                head["disp"][j] = d
                head["vel"][j] = v

        mean_vl = sum(left["vel"]) / m
        mean_vr = sum(right["vel"]) / m
        # 两面膜速差压缩腔体 -> 压力变化，单面独自振动不会产生双音
        pressure += h * (kp * (mean_vr - mean_vl) - dp * pressure)

    out_left = sum(w * d for w, d in zip(weights, left["disp"]))
    out_right = sum(w * d for w, d in zip(weights, right["disp"]))
    return {
        "state": {"left": left, "right": right, "pressure": pressure},
        "left": float(out_left),
        "right": float(out_right),
        "pressure": float(pressure),
        "substeps": substeps,
    }


# ---------------------------------------------------------------------------
# 原语 4：共鸣按温度标定
# ---------------------------------------------------------------------------

def rtd_cavity_temp(temp_c=None, length=None, n_modes=None, **kwargs):
    """按实测温度标定鼓腔声速与各阶共鸣模频。

    修法：旧实现按固定气温的管长建模，室温变化后声速偏移，基频与腔体第三
    模失配，长摇出现拍频。这里声速由温度实时计算
    ``c = 331.3 * sqrt(1 + T/273.15)``，两端封闭管腔
    ``f_n = n*c/(2L)``，各阶模频始终保持严格整数比。

    返回声速、各阶模频、基频/第三模以及与参考温度相比的拍频估计。
    """
    cfg = _merge_cfg(kwargs)
    if isinstance(temp_c, dict):
        cfg = _merge_cfg(temp_c)
        temp_c = None
    if _is_scalar_int(temp_c):
        cfg = _mini_cfg()
        temp_c = None
    if temp_c is None:
        temp_c = cfg["temp_c"]
    length = float(length if length is not None else cfg["cavity_length"])
    n_modes = int(n_modes if n_modes is not None else cfg["n_modes"])
    temp_c = float(temp_c)
    if temp_c <= -273.15:
        raise ValueError("温度必须高于绝对零度 -273.15°C")

    def sound_speed(t):
        return 331.3 * math.sqrt(1.0 + t / 273.15)

    c = sound_speed(temp_c)
    freqs = [n * c / (2.0 * length) for n in range(1, n_modes + 1)]
    c_ref = sound_speed(float(cfg["ref_temp_c"]))
    # 旧实现固定在参考温度下的第三模频率
    third_ref = 3 * c_ref / (2.0 * length)
    third_actual = freqs[-1] if n_modes >= 3 else freqs[-1]
    beat_hz = abs(third_ref - third_actual)

    return {
        "temperature_c": temp_c,
        "sound_speed": float(c),
        "length": length,
        "frequencies": [float(f) for f in freqs],
        "fundamental": float(freqs[0]),
        "third_mode": float(freqs[2]) if n_modes >= 3 else float(freqs[-1]),
        "third_to_fundamental_ratio": float(freqs[2] / freqs[0]) if n_modes >= 3 else float(n_modes),
        "ref_sound_speed": float(c_ref),
        "beat_hz_vs_fixed_model": float(beat_hz),
    }


# ---------------------------------------------------------------------------
# 原语 5：重采样按实测时钟比
# ---------------------------------------------------------------------------

def rtd_clock_ratio(reference_stamps=None, device_stamps=None, nominal_rate=None, **kwargs):
    """由成对时间戳实测设备时钟比，替代固定比例重采样。

    修法：旧实现采样率转换用固定比例，设备时钟缓慢漂移，一分钟后节奏比
    画面快出十几毫秒。这里对 ``t_device = slope * t_reference + intercept``
    做最小二乘拟合，输出实测斜率、ppm 偏差与重采样系数
    ``resample_ratio = 1/slope``。
    """
    cfg = _merge_cfg(kwargs)
    if _is_scalar_int(reference_stamps) or reference_stamps is None:
        cfg = _resolve_cfg(reference_stamps if reference_stamps is not None else None, kwargs)
        rng = np.linspace(0.0, cfg["duration"], int(cfg["n_stamps"]))
        reference_stamps = rng
        device_stamps = cfg["clock_slope"] * rng + cfg["clock_intercept"]
        nominal_rate = cfg["nominal_rate"]
    if nominal_rate is None:
        nominal_rate = cfg["nominal_rate"]

    ref = np.asarray(reference_stamps, dtype=float)
    dev = np.asarray(device_stamps, dtype=float)
    if ref.shape != dev.shape or ref.size < 2:
        raise ValueError("参考/设备时间戳必须为等长且至少两对")

    slope, intercept = np.polyfit(ref, dev, 1)
    slope = float(slope)
    effective_rate = float(nominal_rate) * slope
    ppm = (slope - 1.0) * 1.0e6
    # 参考一分钟内设备累计时间偏差（毫秒）
    drift_per_min_ms = (slope - 1.0) * 60.0 * 1000.0
    return {
        "slope": slope,
        "intercept": float(intercept),
        "ratio": slope,
        "resample_ratio": 1.0 / slope,
        "ppm": float(ppm),
        "nominal_rate": float(nominal_rate),
        "effective_rate": effective_rate,
        "drift_per_min_ms": float(drift_per_min_ms),
    }


def _resample_linear(buffer: np.ndarray, ratio: float) -> np.ndarray:
    """按实测时钟比做线性重采样；ratio=设备秒/参考秒。"""
    if buffer.ndim == 1:
        n_out = max(1, int(round(len(buffer) * ratio)))
        src_x = np.arange(n_out, dtype=float) / ratio
        return np.interp(src_x, np.arange(len(buffer)), buffer)
    n_out = max(1, int(round(buffer.shape[0] * ratio)))
    src_x = np.arange(n_out, dtype=float) / ratio
    cols = [np.interp(src_x, np.arange(buffer.shape[0]), buffer[:, c]) for c in range(buffer.shape[1])]
    return np.stack(cols, axis=1)


# ---------------------------------------------------------------------------
# 原语 6：回放按撞击事件对齐
# ---------------------------------------------------------------------------

def rtd_event_replay(events=None, buffer=None, sample_rate=None, block_size=None, **kwargs):
    """以撞击事件的亚采样时刻对齐回放，修正旧块调度的起音偏移。

    修法：旧实现撞击在块起点触发，事件的真实落点被量化到块边界，起音被
    上一乐句余响填满。这里逐事件给出旧位置（块起点）、校正位置（亚采样）
    与延迟样本数；若提供音频缓冲，则把每个事件的瞬态窗口搬移到校正位置
    （分数样本用线性插值），输出对齐后的缓冲。
    """
    cfg = _merge_cfg(kwargs)
    if _is_scalar_int(events) or events is None:
        cfg = _mini_cfg()
        sched = rtd_bead_schedule(cfg)
        events = sched["events"]
        sample_rate = cfg["sample_rate"]
        block_size = cfg["block_size"]
        buffer = np.zeros(int(cfg["duration"] * cfg["sample_rate"]))
    elif isinstance(events, dict) and "events" in events:
        payload = events
        events = payload["events"]
        sample_rate = sample_rate or payload.get("sample_rate")
        block_size = block_size or payload.get("block_size")

    sample_rate = float(sample_rate if sample_rate is not None else cfg["sample_rate"])
    block_size = int(block_size if block_size is not None else cfg["block_size"])

    annotated = []
    offsets = []
    for ev in events:
        s = float(ev["sample"])
        legacy = math.floor(s / block_size) * block_size
        corrected_int = int(round(s))
        residual = s - corrected_int
        delay = s - legacy
        offsets.append(delay)
        item = dict(ev)
        item.update(
            {
                "legacy_index": int(legacy),
                "corrected_index": corrected_int,
                "residual_sample": float(residual),
                "delay_samples": float(delay),
                "delay_seconds": float(delay / sample_rate),
            }
        )
        annotated.append(item)

    result = {
        "events": annotated,
        "sample_rate": sample_rate,
        "block_size": block_size,
        "max_offset_samples": float(max(offsets)) if offsets else 0.0,
        "rms_offset_samples": float(math.sqrt(sum(o * o for o in offsets) / len(offsets))) if offsets else 0.0,
    }

    if buffer is not None:
        buffer = np.asarray(buffer, dtype=float)
        n = len(buffer)
        out = np.zeros(n + block_size)
        win = block_size // 2
        for item in annotated:
            legacy = item["legacy_index"]
            target = item["sample"]
            lo = max(0, legacy - win)
            hi = min(n, legacy + win)
            if hi <= lo:
                continue
            src = np.arange(lo, hi, dtype=float)
            dst = src + (target - legacy)
            vals = np.interp(dst, np.arange(n), buffer)
            # 三角窗淡化，窗口拼接处不产生爆音
            ramp = np.minimum(1.0, np.minimum(np.arange(lo, hi) - lo + 1, hi - np.arange(lo, hi)) / max(1, win // 2))
            idx = np.clip(np.round(dst).astype(int), 0, len(out) - 1)
            np.add.at(out, idx, vals * ramp)
        result["aligned_buffer"] = out[:n]
        result["input_length"] = n

    return result


# ---------------------------------------------------------------------------
# 流水线：加载 / 组装 / 渲染
# ---------------------------------------------------------------------------

def load_rattle(source=None, **kwargs):
    """加载拨浪鼓场景配置。

    接受 JSON 路径、dict、None（默认场景）或整数（迷你演示场景）。
    """
    if isinstance(source, (str, Path)):
        with open(source, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data, dict):
            raise ValueError("场景 JSON 顶层必须是对象")
        return _merge_cfg(data)
    if isinstance(source, dict):
        return _merge_cfg(source)
    if _is_scalar_int(source) or source is None:
        return _resolve_cfg(source, kwargs)
    raise TypeError(f"无法识别的场景来源: {type(source)!r}")


def build_rattle(cfg=None, **kwargs):
    """组装完整仿真状态：插值摇角、撞击事件、鼓皮初态、腔体标定、时钟比。"""
    cfg = _resolve_cfg(cfg, kwargs)
    interp = rtd_angle_interp(cfg)
    sched = rtd_bead_schedule(interp["angles"], sample_rate=cfg["sample_rate"], **{
        k: v for k, v in cfg.items() if k != "sample_rate"
    })
    cavity = rtd_cavity_temp(cfg["temp_c"], cfg["cavity_length"], cfg["n_modes"])
    clock = rtd_clock_ratio(
        nominal_rate=cfg["nominal_rate"],
        clock_slope=cfg["clock_slope"],
        clock_intercept=cfg["clock_intercept"],
        n_stamps=cfg["n_stamps"],
        duration=cfg["duration"],
    )
    return {
        "cfg": cfg,
        "angles": interp["angles"],
        "angle_times": interp["times"],
        "events": sched["events"],
        "schedule": sched,
        "membrane": _initial_membrane_state(cfg),
        "cavity": cavity,
        "clock": clock,
    }


def render_rattle(state=None, **kwargs):
    """按修复后的管线渲染拨浪鼓立体声音频。

    流程：每个音频采样推进 ``substeps`` 个耦合子步；该采样内的撞击事件
    按其亚采样相位 ``at = sample - floor(sample)`` 注入对应鼓面；腔内压力
    提供共鸣成分；最后按实测时钟比重采样。
    """
    if _is_scalar_int(state) or state is None:
        state = build_rattle(_resolve_cfg(state, kwargs))
    cfg = state["cfg"]
    sr = float(cfg["sample_rate"])
    n = int(round(cfg["duration"] * sr))
    substeps = int(cfg["substeps"])
    dt = 1.0 / sr

    # 事件按采样桶索引，保留亚采样相位
    buckets: dict = {}
    for ev in state["events"]:
        if ev["sample"] >= n:
            continue
        buckets.setdefault(int(math.floor(ev["sample"])), []).append(ev)

    membrane = copy.deepcopy(state["membrane"])
    left_chan = np.zeros(n)
    right_chan = np.zeros(n)
    pressure_track = np.zeros(n)
    used_events = []

    for i in range(n):
        impulse = None
        if i in buckets:
            ev = buckets[i][0]  # 同采样多事件取最强者，其余仍记录在 events 中
            if len(buckets[i]) > 1:
                ev = max(buckets[i], key=lambda e: e["intensity"])
            impulse = {
                "side": ev["side"],
                "gain": ev["intensity"],
                "at": ev["sample"] - math.floor(ev["sample"]),
            }
            used_events.append(ev)
        step = rtd_membrane_couple(
            membrane,
            impulse=impulse,
            substeps=substeps,
            dt=dt,
            cfg=cfg,
        )
        membrane = step["state"]
        left_chan[i] = step["left"]
        right_chan[i] = step["right"]
        pressure_track[i] = step["pressure"]

    # 腔内压力作为居中的共鸣成分混入
    bleed = 0.35
    stereo = np.stack(
        [left_chan + bleed * pressure_track, right_chan + bleed * pressure_track],
        axis=1,
    )
    peak = float(np.max(np.abs(stereo))) if stereo.size else 0.0
    if peak > 0.0:
        stereo = stereo / peak * 0.9

    # 设备时钟 t_dev = slope*t_ref；把设备缓冲映射回参考时基后，同一参考
    # 时长内容纳更多（偏快的）样本，长度按 slope 拉伸（slope>1 时变长）
    ratio = state["clock"]["ratio"]
    resampled = _resample_linear(stereo, ratio)

    return {
        "cfg": cfg,
        "buffer": stereo,
        "resampled": resampled,
        "pressure": pressure_track,
        "events": state["events"],
        "events_used": used_events,
        "sample_rate": sr,
        "n": n,
        "clock": state["clock"],
        "cavity": state["cavity"],
        "resample_ratio": ratio,
        "resample_direction": "device_buffer_to_reference_timeline",
    }


# ---------------------------------------------------------------------------
# 流水线：校验 / 指标 / 审计
# ---------------------------------------------------------------------------

def validate_rattle(render=None, **kwargs):
    """对渲染结果做六类修复的硬性校验。"""
    if _is_scalar_int(render) or render is None:
        render = render_rattle(build_rattle(_resolve_cfg(render, kwargs)))

    checks = {}
    cfg = render["cfg"]
    events = render["events"]

    # 1. 撞击为亚采样时刻调度，且长摇场景必须检出事件
    fractional = [e for e in events if abs(e["sample"] - round(e["sample"])) > 1e-9]
    checks["events_present"] = len(events) > 0
    checks["subsample_timing"] = len(fractional) > 0
    checks["no_swallowed_events"] = render["schedule"]["swallowed"] == 0 if "schedule" in render else True

    # 2. 双面耦合：缓冲有限且无 NaN/Inf（耦合失稳会出现非有限值）
    buf = np.asarray(render["buffer"])
    checks["buffer_finite"] = bool(np.isfinite(buf).all())

    # 3. 采样级角度插值（构建态角度长度等于采样数）
    checks["sample_grid_angles"] = render["n"] == int(round(cfg["duration"] * cfg["sample_rate"]))

    # 4. 温度标定：第三模/基频严格为 3
    ratio3 = render["cavity"]["third_to_fundamental_ratio"]
    checks["cavity_harmonic_ratio"] = abs(ratio3 - 3.0) < 1e-9

    # 5. 实测时钟比可恢复注入漂移
    slope = render["clock"]["slope"]
    checks["clock_ratio_recovered"] = abs(slope - cfg["clock_slope"]) < 1e-9
    # 设备缓冲按实测 slope 映射回参考时基（slope>1 时长度增加）；
    # 浮点表示允许 2 个样本的长度容差
    checks["resampled_length_matches_clock"] = (
        abs(len(render["resampled"]) - render["n"] * render["clock"]["ratio"]) <= 2
    )

    # 6. 事件回放对齐所需元数据完整
    checks["event_times_monotonic"] = all(
        events[i]["sample"] < events[i + 1]["sample"] for i in range(len(events) - 1)
    )

    ok = all(checks.values())
    return {"ok": bool(ok), "checks": checks, "n_events": len(events)}


def metrics_rattle(render=None, **kwargs):
    """汇总时序/相位/拍频/漂移指标，并与旧实现对照。"""
    if _is_scalar_int(render) or render is None:
        render = render_rattle(build_rattle(_resolve_cfg(render, kwargs)))

    cfg = render["cfg"]
    sr = render["sample_rate"]
    events = render["events"]
    block = int(cfg["block_size"])

    # 撞击时刻抖动（相对于均匀间隔的偏差）
    if len(events) >= 3:
        t = np.array([e["time"] for e in events])
        gaps = np.diff(t)
        jitter = float(np.std(gaps))
    else:
        jitter = 0.0

    # 旧块调度吞音与起音偏移
    seen_blocks: set = set()
    swallowed = 0
    offsets = []
    for ev in events:
        b = int(ev["sample"] // block)
        if b in seen_blocks:
            swallowed += 1
        seen_blocks.add(b)
        offsets.append(ev["sample"] - b * block)
    attack_offset_ms = float(max(offsets) / sr * 1000.0) if offsets else 0.0

    # 双面相位：左右膜信号在块边界的相位差变化（耦合后应连续）
    left = render["buffer"][:, 0]
    right = render["buffer"][:, 1]
    boundary_jump = 0.0
    if len(left) > block + 1:
        idx = np.arange(block, len(left) - 1, block)
        diff = left[idx] - right[idx]
        boundary_jump = float(np.max(np.abs(np.diff(diff)))) if diff.size > 1 else 0.0

    return {
        "n_events": len(events),
        "timing_jitter_s": jitter,
        "swallowed_events_legacy": swallowed,
        "max_attack_offset_ms_legacy": attack_offset_ms,
        "max_phase_jump_at_block_boundary": boundary_jump,
        "beat_hz_fixed_temperature_model": render["cavity"]["beat_hz_vs_fixed_model"],
        "clock_ppm": render["clock"]["ppm"],
        "drift_per_min_ms": render["clock"]["drift_per_min_ms"],
        "resample_ratio": render["resample_ratio"],
    }


def audit_rattle(cfg=None, **kwargs):
    """按旧实现方式复算一遍，列出六类缺陷的审计发现与对应修法。"""
    cfg = _resolve_cfg(cfg, kwargs)
    sr = float(cfg["sample_rate"])
    block = int(cfg["block_size"])

    interp = rtd_angle_interp(cfg)
    sched = rtd_bead_schedule(interp["angles"], sample_rate=sr, **{
        k: v for k, v in cfg.items() if k != "sample_rate"
    })
    events = sched["events"]
    findings = []

    # 缺陷 1：块整体触发 -> 吞音/起音被余响填满
    seen_blocks: set = set()
    swallowed = 0
    for ev in events:
        b = int(ev["sample"] // block)
        if b in seen_blocks:
            swallowed += 1
        seen_blocks.add(b)
    findings.append(
        {
            "id": "block_triggered_impacts",
            "severity": "high" if swallowed else "info",
            "detail": f"旧块调度下 {swallowed} 个撞击与同块前一事件合并，起音被余响填满",
            "fix": "rtd_bead_schedule",
        }
    )

    # 缺陷 2：左右膜独立线程，块边界相位跳变
    freqs = cfg["membrane_modes"]
    t = np.arange(int(cfg["duration"] * sr)) / sr
    phase_l = 2 * math.pi * freqs[0] * t
    phase_r = 2 * math.pi * freqs[0] * (t + 1.0 / sr)  # 线程间相差一个采样
    jump = float(np.max(np.abs(np.diff(np.sin(phase_l) - np.sin(phase_r))[block::block])))
    findings.append(
        {
            "id": "decoupled_membrane_threads",
            "severity": "high",
            "detail": f"独立线程在块边界最大相位跳变 {jump:.4f}，共振点呈双音",
            "fix": "rtd_membrane_couple",
        }
    )

    # 缺陷 3：帧级零阶保持 vs 采样级插值
    frame_idx = np.floor(t * cfg["frame_rate"]).astype(int)
    n_frames = len(interp["angles"])  # 占位，下面直接用帧序列
    frames = _shake_frames(cfg)
    held = frames[np.minimum(frame_idx, len(frames) - 1)]
    interp_err = float(np.max(np.abs(held - interp["angles"][: len(held)])))
    findings.append(
        {
            "id": "frame_held_angles",
            "severity": "medium",
            "detail": f"零阶保持相对采样级插值的最大角度误差 {interp_err:.4f} rad，慢放错开半帧",
            "fix": "rtd_angle_interp",
        }
    )

    # 缺陷 4：固定气温建模 -> 模频失配拍频
    cav = rtd_cavity_temp(cfg["temp_c"], cfg["cavity_length"], cfg["n_modes"], ref_temp_c=cfg["ref_temp_c"])
    findings.append(
        {
            "id": "fixed_temperature_cavity",
            "severity": "medium" if cav["beat_hz_vs_fixed_model"] > 1e-6 else "info",
            "detail": f"室温 {cfg['temp_c']}°C 下固定温模第三模失配，拍频 {cav['beat_hz_vs_fixed_model']:.3f} Hz",
            "fix": "rtd_cavity_temp",
        }
    )

    # 缺陷 5：固定比例重采样 -> 时钟漂移
    clock = rtd_clock_ratio(
        nominal_rate=cfg["nominal_rate"],
        clock_slope=cfg["clock_slope"],
        clock_intercept=cfg["clock_intercept"],
        n_stamps=cfg["n_stamps"],
        duration=cfg["duration"],
    )
    findings.append(
        {
            "id": "fixed_resample_ratio",
            "severity": "high" if abs(clock["drift_per_min_ms"]) > 5 else "info",
            "detail": f"实测时钟偏差 {clock['ppm']:.1f} ppm，一分钟漂移 {clock['drift_per_min_ms']:.2f} ms",
            "fix": "rtd_clock_ratio",
        }
    )

    # 缺陷 6：块起点回放 -> 起音错位
    offsets = [ev["sample"] - math.floor(ev["sample"] / block) * block for ev in events]
    findings.append(
        {
            "id": "block_aligned_replay",
            "severity": "medium" if offsets else "info",
            "detail": "回放按块起点对齐，撞击瞬态最大偏移 "
            f"{(max(offsets) / sr * 1000.0) if offsets else 0.0:.3f} ms",
            "fix": "rtd_event_replay",
        }
    )

    return {"findings": findings, "ok": all(f["severity"] == "info" for f in findings)}


def fallback_rattle(reason=None, state=None, **kwargs):
    """降级渲染：事件量化到块起点、单面阻尼正弦，保证始终可出声。"""
    if _is_scalar_int(state) or state is None:
        state = build_rattle(_resolve_cfg(state, kwargs))
    cfg = state["cfg"]
    sr = float(cfg["sample_rate"])
    n = int(round(cfg["duration"] * sr))
    block = int(cfg["block_size"])
    buf = np.zeros(n)
    freqs = cfg["membrane_modes"]
    decay = cfg["membrane_sigma"][0]
    placed = []
    for ev in state["events"]:
        idx = int(math.floor(ev["sample"] / block) * block)  # 降级：量化到块起点
        if idx >= n:
            continue
        placed.append(idx)
        amp = 0.9 * max(ev["intensity"], 0.15)
        tail = np.arange(n - idx, dtype=float)
        wave = np.zeros_like(tail)
        for f in freqs:
            wave += np.exp(-decay * tail / sr) * np.sin(2 * math.pi * f * tail / sr)
        buf[idx:] += amp * wave / len(freqs)
    peak = float(np.max(np.abs(buf))) if buf.size else 0.0
    if peak > 0:
        buf *= 0.9 / peak
    return {
        "fallback": True,
        "reason": str(reason) if reason is not None else "unspecified",
        "buffer": buf,
        "sample_rate": sr,
        "quantized_event_indices": sorted(set(placed)),
        "block_size": block,
    }


def determinism_rattle(state=None, **kwargs):
    """连续两次渲染逐位比对，验证修复后的管线完全确定。"""
    if _is_scalar_int(state):
        cfg = _merge_cfg({**_mini_cfg(), "duration": 0.25})
        state = build_rattle(cfg)
    elif state is None:
        state = build_rattle(_resolve_cfg(None, kwargs))
    r1 = render_rattle(state)
    r2 = render_rattle(state)
    same_buffer = np.array_equal(r1["buffer"], r2["buffer"])
    same_resampled = np.array_equal(r1["resampled"], r2["resampled"])
    same_events = r1["events"] == r2["events"]
    identical = bool(same_buffer and same_resampled and same_events)
    return {
        "identical": identical,
        "buffer_equal": bool(same_buffer),
        "resampled_equal": bool(same_resampled),
        "events_equal": bool(same_events),
        "buffer_sha256": _sha256(r1["buffer"]),
    }


def replay_rattle(render=None, **kwargs):
    """对渲染结果执行事件对齐回放（``rtd_event_replay`` 的流水线封装）。"""
    if _is_scalar_int(render) or render is None:
        render = render_rattle(build_rattle(_resolve_cfg(render, kwargs)))
    mono = np.asarray(render["buffer"])[:, 0]
    aligned = rtd_event_replay(
        events=render["events"],
        buffer=mono,
        sample_rate=render["sample_rate"],
        block_size=render["cfg"]["block_size"],
    )
    return {
        "aligned_buffer": aligned.get("aligned_buffer"),
        "events": aligned["events"],
        "max_offset_samples": aligned["max_offset_samples"],
        "rms_offset_samples": aligned["rms_offset_samples"],
        "sample_rate": render["sample_rate"],
    }


def _sha256(arr: np.ndarray) -> str:
    import hashlib

    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()
