import pytest
import av.rattle as mod

CASES = [
    ("rtd_bead_schedule", (1,)),
    ("rtd_membrane_couple", (1,)),
    ("rtd_angle_interp", (1,)),
    ("rtd_cavity_temp", (1,)),
    ("rtd_clock_ratio", (1,)),
    ("rtd_event_replay", (1,)),
    ("load_rattle", (1,)),
    ("build_rattle", (1,)),
    ("render_rattle", (1,)),
    ("validate_rattle", (1,)),
    ("metrics_rattle", (1,)),
    ("audit_rattle", (1,)),
    ("fallback_rattle", (1,)),
    ("determinism_rattle", (1,)),
    ("replay_rattle", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
