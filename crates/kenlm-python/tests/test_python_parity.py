import copy
import importlib
import importlib.util
import math
import os
import sys
from pathlib import Path

import pytest


def repo_root():
    path = Path(__file__).resolve()
    for parent in path.parents:
        if (parent / "lm" / "test.arpa").exists():
            return parent
    raise RuntimeError("could not locate repository root")


ROOT = repo_root()


def import_kenlm():
    try:
        return importlib.import_module("kenlm")
    except ModuleNotFoundError:
        pass

    module_path = os.environ.get("KENLM_PYTHON_MODULE")
    candidates = [Path(module_path)] if module_path else []
    candidates.extend(
        [
            ROOT / "target" / "debug" / "libkenlm.so",
            ROOT / "target" / "release" / "libkenlm.so",
        ]
    )
    for candidate in candidates:
        if not candidate.exists():
            continue
        spec = importlib.util.spec_from_file_location("kenlm", candidate)
        module = importlib.util.module_from_spec(spec)
        sys.modules["kenlm"] = module
        spec.loader.exec_module(module)
        return module

    raise ModuleNotFoundError(
        "kenlm is not installed and target/{debug,release}/libkenlm.so was not found; "
        "run `cargo build -p kenlm-python` or `maturin develop` first"
    )


kenlm = import_kenlm()


def fixture_path(name):
    return str(ROOT / "lm" / name)


def assert_close(left, right, tol=1e-6):
    assert math.isclose(left, right, rel_tol=0.0, abs_tol=tol)


def test_model_config_and_language_model_alias_load_fixture():
    config = kenlm.Config()
    config.load_method = kenlm.LoadMethod.READ
    config.show_progress = False
    config.arpa_complain = kenlm.ARPALoadComplain.NONE

    model = kenlm.Model(fixture_path("test.arpa"), config)
    alias = kenlm.LanguageModel(fixture_path("test.arpa"), config)

    assert model.order == 5
    assert alias.order == model.order
    assert model.path == fixture_path("test.arpa")
    assert "test.arpa" in repr(model)
    assert "looking" in model
    assert "notinvocab" not in model
    assert config.load_method == kenlm.LoadMethod.READ
    assert config.show_progress is False
    assert config.arpa_complain == kenlm.ARPALoadComplain.NONE
    assert config.unknown_missing_logprob == -100.0


def test_score_full_scores_and_perplexity_match_expected_fixture_values():
    model = kenlm.Model(fixture_path("test.arpa"))

    scores = model.full_scores("looking on a little more")

    assert [ngram_length for _, ngram_length, _ in scores] == [2, 3, 4, 5, 5, 1]
    assert [oov for _, _, oov in scores] == [False, False, False, False, False, False]
    assert_close(scores[0][0], -0.4846522)
    assert_close(scores[4][0], -0.001813953)
    assert_close(scores[5][0], -2.3446388)
    assert_close(model.score("looking on a little more"), sum(score for score, _, _ in scores))

    word_count_with_eos = 6
    expected_perplexity = 10.0 ** (-model.score("looking on a little more") / word_count_with_eos)
    assert_close(model.perplexity("looking on a little more"), expected_perplexity)


def test_full_scores_respect_bos_eos_and_oov_handling():
    model = kenlm.Model(fixture_path("test.arpa"))
    scores = model.full_scores("notinvocab however", False, False)

    assert len(scores) == 2
    assert scores[0][2] is True
    assert scores[0][1] == 1
    assert scores[1][1] == 2
    assert_close(model.score("notinvocab however", False, False), sum(score for score, _, _ in scores))

    no_eos_scores = model.full_scores("looking on", True, False)
    with_eos_scores = model.full_scores("looking on", True, True)
    assert len(no_eos_scores) == 2
    assert len(with_eos_scores) == 3

    nounk = kenlm.Model(fixture_path("test_nounk.arpa"))
    nounk_scores = nounk.full_scores("notinvocab however", False, False)
    assert nounk_scores[0][2] is True
    assert_close(nounk_scores[0][0], -100.0)


def test_state_basescore_basefullscore_copy_and_hash_behave_incrementally():
    model = kenlm.Model(fixture_path("test.arpa"))
    state = kenlm.State()
    out = kenlm.State()

    assert state == out
    assert hash(state) == hash(out)

    model.BeginSentenceWrite(state)
    assert state != out
    assert copy.copy(state) == state
    assert copy.deepcopy(state) == state

    first = model.BaseScore(state, "looking", out)
    assert_close(first, -0.4846522)
    assert out != state

    full_out = kenlm.State()
    full = model.BaseFullScore(out, "on", full_out)
    assert repr(full) == f"FullScoreReturn({full.log_prob!r}, {full.ngram_length!r}, {full.oov!r})"
    assert_close(full.log_prob, -0.3488368)
    assert full.ngram_length == 3
    assert full.oov is False

    assert_close(first + full.log_prob, model.score("looking on", True, False))
    model.NullContextWrite(state)
    assert state == kenlm.State()


def test_threads_can_score_one_model():
    from concurrent.futures import ThreadPoolExecutor

    model = kenlm.Model(str(ROOT / "lm" / "test.arpa"))
    sentences = ["looking on a little", "also would consider higher"] * 50
    expected = [model.score(sentence) for sentence in sentences]
    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(model.score, sentences)) == expected
        full = list(pool.map(lambda text: list(model.full_scores(text)), sentences))
    assert [sum(score for score, _, _ in scores) for scores in full] == [
        pytest.approx(score, abs=1e-4) for score in expected
    ]


def test_non_breaking_space_is_part_of_a_word():
    model = kenlm.Model(str(ROOT / "lm" / "test.arpa"))
    assert len(list(model.full_scores("looking\u00a0on", bos=False, eos=False))) == 1
