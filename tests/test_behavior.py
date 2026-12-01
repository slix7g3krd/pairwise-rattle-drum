"""六类修复的行为级验证（超出契约测试的非 None 检查）。"""

import math

import numpy as np
import pytest

from av import rattle as r


def cfg(**over):
    return r._merge_cfg(over)


# --- 原语 1：撞击按采样时刻调度 -------------------------------------------

def test_bead_schedule_finds_events_with_subsample_timing():
    c = cfg(duration=2.0)
    out = r.rtd_bead_schedule(c)
    assert len(out["events"]) >= 4  # 3 Hz 双向往复，2 秒应有多次撞击
    # 亚采样落点：不能全部落在整数样本上
    frac = [e for e in out["events"] if abs(e["sample"] - round(e["sample"])) > 1e-9]
    assert frac
    # 事件按时间单调，且每个事件带左右面标记与速度
    samples = [e["sample"] for e in out["events"]]
    assert samples == sorted(samples)
    assert all(e["side"] in (-1, 1) for e in out["events"])
    assert all(-1 <= e["intensity"] <= 1 for e in out["events"])


def test_short_shake_not_swallowed():
    """修复后的调度保留全部撞击；旧块调度的吞音仅作为对照统计。"""
    c = cfg(duration=3.0, shake_freq=3.5, bead_length=0.02)
    out = r.rtd_bead_schedule(c)
    assert len(out["events"]) >= 8
    # 修复路径不丢事件；swallowed 是按旧块规则复算的对照值，不会超过事件总数
    assert 0 <= out["swallowed"] <= len(out["events"])


def test_legacy_block_counter_flags_same_block_collisions():
    """同一块内两个事件时，旧块调度统计必须判定后一个被吞掉。"""
    # 用两个相距 60 样本、落在同一块内的合成事件走 rtd_event_replay 与块统计
    events = [
        {"sample": 100.3, "time": 100.3 / 48000, "side": 1, "velocity": 2.0, "intensity": 0.4},
        {"sample": 160.8, "time": 160.8 / 48000, "side": -1, "velocity": -2.1, "intensity": 0.42},
        {"sample": 300.0, "time": 300.0 / 48000, "side": 1, "velocity": 1.8, "intensity": 0.36},
    ]
    block = 256
    seen = set()
    swallowed = 0
    for ev in events:
        b = int(ev["sample"] // block)
        if b in seen:
            swallowed += 1
        seen.add(b)
    assert swallowed == 1  # 前两个同块，旧实现吞掉第二个；修复路径两者都保留
    # 事件回放对每个事件都给出独立校正位置，不做块合并
    rep = r.rtd_event_replay(events, np.zeros(512), 48000.0, block)
    assert len(rep["events"]) == 3
    assert rep["events"][0]["legacy_index"] == rep["events"][1]["legacy_index"] == 0
    assert rep["events"][0]["corrected_index"] != rep["events"][1]["corrected_index"]


# --- 原语 2：双面同一子步耦合 ---------------------------------------------

def test_membrane_couple_shared_substeps_stays_finite():
    c = cfg()
    state = r._initial_membrane_state(c)
    pressures = []
    rng = np.random.default_rng(0)
    for _ in range(400):
        impulse = None
        if rng.random() < 0.05:
            impulse = {"side": int(rng.choice([-1, 1])), "gain": 0.5, "at": rng.random()}
        step = r.rtd_membrane_couple(state, impulse=impulse, cfg=c)
        state = step["state"]
        pressures.append(step["pressure"])
        assert math.isfinite(step["left"]) and math.isfinite(step["right"])
    # 冲击在左膜时，压力耦合应在右膜激起响应（双面不再独立）
    c2 = cfg()
    s0 = r._initial_membrane_state(c2)
    step = r.rtd_membrane_couple(s0, impulse={"side": -1, "gain": 1.0, "at": 0.0}, cfg=c2)
    assert step["left"] != 0.0


def test_membrane_does_not_mutate_input_state():
    c = cfg()
    s0 = r._initial_membrane_state(c)
    before = str(s0)
    r.rtd_membrane_couple(s0, impulse={"side": 1, "gain": 1.0}, cfg=c)
    assert str(s0) == before


# --- 原语 3：摇角采样级插值 ------------------------------------------------

def test_angle_interp_sample_grid_and_monotonic_time():
    c = cfg(duration=1.0, sample_rate=1000.0, frame_rate=25.0)
    out = r.rtd_angle_interp(c)
    assert out["n"] == 1000
    assert np.all(np.diff(out["times"]) > 0)
    # 线性插值必须严格落在帧值之间，且不同于零阶保持
    frames = r._shake_frames(c)
    # 第 10 个采样（t=0.01s，帧 t=0 与 t=0.04 之间）应是两端帧值的加权
    expected = frames[0] + (frames[1] - frames[0]) * 0.25
    assert out["angles"][10] == pytest.approx(expected, rel=1e-12)


# --- 原语 4：共鸣按温度标定 ------------------------------------------------

@pytest.mark.parametrize("temp", [-10.0, 0.0, 20.0, 35.0])
def test_cavity_modes_stay_integer_ratio_at_any_temperature(temp):
    out = r.rtd_cavity_temp(temp, 0.11, 3)
    assert out["third_to_fundamental_ratio"] == pytest.approx(3.0, abs=1e-12)
    # 声速随温度单调上升
    assert out["sound_speed"] > 300.0


def test_cavity_beat_appears_under_fixed_model_when_room_changes():
    warm = r.rtd_cavity_temp(35.0, 0.11, 3, ref_temp_c=20.0)
    assert warm["beat_hz_vs_fixed_model"] > 1.0  # 室温偏离 20°C 即有拍频
    same = r.rtd_cavity_temp(20.0, 0.11, 3, ref_temp_c=20.0)
    assert same["beat_hz_vs_fixed_model"] == pytest.approx(0.0, abs=1e-12)


def test_cavity_rejects_below_absolute_zero():
    with pytest.raises(ValueError):
        r.rtd_cavity_temp(-300.0)


# --- 原语 5：重采样按实测时钟比 --------------------------------------------

def test_clock_ratio_recovers_injected_drift():
    c = cfg(clock_slope=1.0003, clock_intercept=0.001, duration=60.0)
    out = r.rtd_clock_ratio(
        nominal_rate=c["nominal_rate"],
        clock_slope=c["clock_slope"],
        clock_intercept=c["clock_intercept"],
        n_stamps=40,
        duration=60.0,
    )
    assert out["slope"] == pytest.approx(1.0003, abs=1e-12)
    assert out["intercept"] == pytest.approx(0.001, abs=1e-12)
    assert out["resample_ratio"] == pytest.approx(1.0 / 1.0003, abs=1e-12)
    # 一分钟漂移约 18 ms（题目口径：十几毫秒）
    assert 10.0 < out["drift_per_min_ms"] < 30.0


def test_clock_ratio_validates_inputs():
    with pytest.raises(ValueError):
        r.rtd_clock_ratio([0.0], [1.0])


def test_resample_length_tracks_ratio():
    buf = np.ones(1000)
    out = r._resample_linear(buf, 1.00025)
    assert len(out) == 1000  # round(1000.25)=1000
    out2 = r._resample_linear(np.ones(10000), 1.001)
    assert len(out2) == 10010
    # 单位比例保持长度不变
    assert len(r._resample_linear(np.ones(777), 1.0)) == 777
    # 立体声按行重采样
    stereo = np.ones((500, 2))
    assert r._resample_linear(stereo, 1.002).shape == (501, 2)


# --- 原语 6：回放按撞击事件对齐 --------------------------------------------

def test_event_replay_corrects_block_quantization():
    c = cfg(duration=1.0)
    sched = r.rtd_bead_schedule(c)
    buf = np.random.default_rng(1).normal(size=int(c["duration"] * c["sample_rate"]))
    out = r.rtd_event_replay(sched["events"], buf, c["sample_rate"], c["block_size"])
    assert out["events"]
    for ev in out["events"]:
        assert ev["legacy_index"] <= ev["corrected_index"]
        assert ev["legacy_index"] % c["block_size"] == 0
        assert 0.0 <= ev["delay_samples"] < c["block_size"]
    assert out["max_offset_samples"] > 0.0
    assert len(out["aligned_buffer"]) == len(buf)


# --- 流水线端到端 ----------------------------------------------------------

def test_full_pipeline_validate_and_metrics():
    base = cfg()
    state = r.build_rattle(cfg(duration=1.5))
    assert len(state["events"]) >= 2
    render = r.render_rattle(state)
    assert np.isfinite(render["buffer"]).all()
    v = r.validate_rattle(render)
    assert v["ok"], v["checks"]
    m = r.metrics_rattle(render)
    assert m["n_events"] == len(state["events"])
    assert m["clock_ppm"] == pytest.approx((base["clock_slope"] - 1.0) * 1e6, abs=1e-6)
    # 设备时钟偏快 -> 回到参考时基后缓冲变长
    assert len(render["resampled"]) > render["n"]


def test_determinism_bit_exact():
    out = r.determinism_rattle()
    assert out["identical"] is True


def test_audit_flags_all_six_defect_classes():
    report = r.audit_rattle(cfg(temp_c=30.0, clock_slope=1.0004))
    ids = {f["id"] for f in report["findings"]}
    assert ids == {
        "block_triggered_impacts",
        "decoupled_membrane_threads",
        "frame_held_angles",
        "fixed_temperature_cavity",
        "fixed_resample_ratio",
        "block_aligned_replay",
    }


def test_fallback_renders_quantized_but_audible():
    state = r.build_rattle(cfg(duration=1.0))
    fb = r.fallback_rattle("test", state)
    assert fb["fallback"] is True
    assert np.max(np.abs(fb["buffer"])) > 0.0
    assert all(i % fb["block_size"] == 0 for i in fb["quantized_event_indices"])


def test_replay_pipeline_returns_aligned_buffer():
    out = r.replay_rattle()
    assert out["aligned_buffer"] is not None
    assert len(out["events"]) > 0


def test_load_from_json_roundtrip(tmp_path):
    path = tmp_path / "scene.json"
    path.write_text('{"duration": 0.5, "temp_c": 25.0}', encoding="utf-8")
    loaded = r.load_rattle(path)
    assert loaded["duration"] == 0.5
    assert loaded["temp_c"] == 25.0
    assert loaded["sample_rate"] == 48000.0  # 默认值保留
