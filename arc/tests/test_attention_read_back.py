"""The fixed-benchmark and bench workers read Inkling's attention switches back from the module (resin_worker
inkling_attention, inkling_worker _attention_read_back): FAR_LOOP, FAR_FA, SHEAR_BIAS and far_flash's call count."""
import sys
import types

from infra.launcher import resin_worker


def test_the_read_back_takes_the_module_answers_and_tolerates_missing_switches(monkeypatch):
    mod = types.SimpleNamespace(far_loop=lambda: False, far_fa=lambda: True, shear_on=lambda: True, FAR_FA_CALLS=[3],
                                FAR_FA="RESIN_INKLING_FAR_FA",
                                shear_bias=lambda logits, cu, used, n: None)  # the kernel wrapper, never called
    pkg = types.ModuleType("resin_models_cuda.inkling2")
    pkg.attention_sm90 = mod
    monkeypatch.setitem(sys.modules, "resin_models_cuda", types.ModuleType("resin_models_cuda"))
    monkeypatch.setitem(sys.modules, "resin_models_cuda.inkling2", pkg)
    monkeypatch.setitem(sys.modules, "resin_models_cuda.inkling2.attention_sm90", mod)
    monkeypatch.setenv("RESIN_INKLING_FAR_FA", "1")
    got = resin_worker.inkling_attention()
    assert got["far_fa"] is True and got["far_loop"] is False and got["shear_bias"] is True
    assert got["shear_project"] is None  # a module without the switch
    assert got["far_fa_calls"] == 3 and got["env"]["RESIN_INKLING_FAR_FA"] == "1"


def test_the_read_back_takes_every_inkling_switch_of_both_modules(monkeypatch):
    attention = types.SimpleNamespace(far_fa=lambda: True, shear_on=lambda: True, shear_project_on=lambda: True,
                                      FAR_FA="RESIN_INKLING_FAR_FA", SHEAR_BIAS="RESIN_INKLING_SHEAR_BIAS", FAR_FA_CALLS=[2])
    triton = types.SimpleNamespace(loop_mix_rows=lambda: True, LOOP_MIX_ROWS="RESIN_INKLING_LOOP_MIX_ROWS",
                                   CONV_ROWS="RESIN_INKLING_CONV_ROWS")
    pkg = types.ModuleType("resin_models_cuda.inkling2")
    pkg.attention_sm90, pkg.triton = attention, triton
    monkeypatch.setitem(sys.modules, "resin_models_cuda", types.ModuleType("resin_models_cuda"))
    monkeypatch.setitem(sys.modules, "resin_models_cuda.inkling2", pkg)
    monkeypatch.setitem(sys.modules, "resin_models_cuda.inkling2.attention_sm90", attention)
    monkeypatch.setitem(sys.modules, "resin_models_cuda.inkling2.triton", triton)
    monkeypatch.setenv("RESIN_INKLING_LOOP_MIX_ROWS", "1")
    monkeypatch.delenv("RESIN_INKLING_CONV_ROWS", raising=False)
    got = resin_worker.inkling_attention()
    assert got["loop_mix_rows"] is True and got["shear_project"] is True and got["conv_rows"] is None
    assert got["env"]["RESIN_INKLING_LOOP_MIX_ROWS"] == "1" and got["env"]["RESIN_INKLING_CONV_ROWS"] is None
    assert set(got["env"]) == {"RESIN_INKLING_FAR_FA", "RESIN_INKLING_SHEAR_BIAS", "RESIN_INKLING_LOOP_MIX_ROWS",
                               "RESIN_INKLING_CONV_ROWS"}
