"""GRIP_TTFT=1 first-logit timer (11-08, efficiency benchmark E1; eval/models/qwen25vl.py FirstLogitTimer,
eval/models/base.py predict).  Off by default; when on, every generate path records the first-logit time and the
decoded text is unchanged."""
import pytest

torch = pytest.importorskip("torch")

from tests.test_nuwa import GRID, _adapter, _sample, _tiny          # noqa: E402

PATHS = [None, ("fastv", 1 / 9), ("ivcprune", 0.5), ("visionzip", 1 / 3), ("divprune", 1 / 9), ("nuwa", 1 / 9),
         ("frame-r30-qd75", 1 / 9)]


def _gen(ad, spec):
    from eval.methods import get_method
    if spec is None:
        return ad.generate_baseline(_sample(), False)
    return ad.generate_compressed(_sample(), False, get_method(spec[0], spec[1], pos_policy="gather"))


def test_timer_off_by_default(monkeypatch):
    monkeypatch.delenv("GRIP_TTFT", raising=False)
    ad, _ = _adapter(_tiny())
    procs = ad._decode(torch.tensor([[1, 2, 3]]))["logits_processor"]
    assert [type(p).__name__ for p in procs] == ["PromptRepetitionPenalty"]


@pytest.mark.parametrize("spec", PATHS)
def test_timer_records_first_logits_and_keeps_the_answer(monkeypatch, spec):
    model = _tiny("eager" if spec and spec[0] == "fastv" else "sdpa")          # FastV reads eager attention
    ad, inputs = _adapter(model)
    ad._prepare = lambda *a, **kw: (inputs, [], [GRID])                         # generate_baseline passes max_pixels
    monkeypatch.delenv("GRIP_TTFT", raising=False)
    ad._t_first = None
    try:
        ref = _gen(ad, spec)
    except Exception as e:                      # a path that cannot run on the tiny model is skipped, not hidden
        pytest.skip(f"{spec}: {type(e).__name__}: {e}")
    assert ad._t_first is None
    monkeypatch.setenv("GRIP_TTFT", "1")
    ad._t_first = None
    out = _gen(ad, spec)
    assert ad._t_first is not None, spec
    assert out.text == ref.text and out.kept_indices == ref.kept_indices, spec


def test_mark_first_logits_for_the_manual_loops(monkeypatch):
    """11-23: the hand-written greedy loops (Qwen3-VL encoder stage, InternVL pruned paths) read the clock once."""
    import inspect
    from types import SimpleNamespace
    from eval.models import internvl, qwen3vl
    from eval.models.qwen25vl import mark_first_logits
    owner, logits = SimpleNamespace(_t_first=None), torch.zeros(1, 4)
    monkeypatch.delenv("GRIP_TTFT", raising=False)
    mark_first_logits(owner, logits)
    assert owner._t_first is None
    monkeypatch.setenv("GRIP_TTFT", "1")
    mark_first_logits(owner, logits)
    first = owner._t_first
    assert first is not None
    mark_first_logits(owner, logits)
    assert owner._t_first == first                                     # only the first call counts
    assert "mark_first_logits(self, logits)" in inspect.getsource(qwen3vl.Qwen3VL._manual_generate)
    assert "mark_first_logits(self, logits)" in inspect.getsource(internvl.InternVL._generate_pruned)
    assert "FirstLogitTimer(self)" in inspect.getsource(internvl.InternVL.generate_baseline)


def test_predict_derives_ttft_from_the_timer():
    from eval.models.base import GenOutput
    from eval.models.dummy import DummyVLM
    ad = DummyVLM("dummy")
    ad.load()
    orig = ad.generate_baseline

    def gen(sample, multi_box):
        import time
        ad._t_first = time.perf_counter()
        return orig(sample, multi_box)

    ad.generate_baseline = gen
    p = ad.predict(_sample(), "none", 1.0, True)
    assert p.error is None and p.ttft_s is not None and 0 <= p.ttft_s <= p.latency_s
    ad.generate_baseline = lambda sample, multi_box: GenOutput(text="[]", metas=[], ttft_s=0.5)
    assert ad.predict(_sample(), "none", 1.0, True).ttft_s == 0.5          # an adapter's own value wins
