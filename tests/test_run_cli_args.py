"""
Harness: ``src.main`` CLI arguments for fixed-date runs (v1.18.0).

- Existing modes unchanged: no args = dry run, ``--full`` = 1000 x 252 random.
- ``--start-date`` (+ ``--end-date`` xor ``--days``, default 252) = one fixed-date run.
- Invalid combinations exit with code 2 (argparse); invalid periods return 2 before
  any data collection.

How to run
----------
From repo root::

    python -m pytest tests/test_run_cli_args.py -q
"""

from __future__ import annotations

import pytest

from src.main import main, parse_run_args
from tests.harness import mock_storage


def test_no_args_is_unchanged_dry_run():
    args = parse_run_args([])
    assert args.mode == "dry"
    assert (args.n_sim, args.days, args.sample) == (1, 60, 50)
    assert args.out_file == "logs/simulation_report_dry.csv"
    assert args.no_fetch is False


def test_full_is_unchanged_random_1000():
    args = parse_run_args(["--full"])
    assert args.mode == "full"
    assert (args.n_sim, args.days, args.sample) == (1000, 252, None)
    assert args.out_file == "logs/simulation_report_full.csv"


def test_start_date_defaults_to_252_days():
    args = parse_run_args(["--start-date", "2021-03-04"])
    assert args.mode == "fixed"
    assert args.start_date == "2021-03-04"
    assert args.fixed_days == 252
    assert args.end_date is None
    assert args.n_sim == 1
    assert args.out_file == "logs/simulation_report_fixed.csv"


def test_start_and_end_date_with_no_fetch():
    args = parse_run_args(["--start-date", "2021-03-04", "--end-date", "2022-01-03", "--no-fetch"])
    assert args.end_date == "2022-01-03"
    assert args.fixed_days is None
    assert args.no_fetch is True


def test_explicit_days():
    args = parse_run_args(["--start-date", "2021-03-04", "--days", "126"])
    assert args.fixed_days == 126


@pytest.mark.parametrize(
    "argv",
    [
        ["--start-date", "2021-03-04", "--end-date", "2022-01-03", "--days", "10"],
        ["--full", "--start-date", "2021-03-04"],
        ["--days", "10"],
        ["--end-date", "2022-01-03"],
        ["--start-date", "2021/03/04"],
    ],
)
def test_invalid_combinations_exit_2(argv):
    with pytest.raises(SystemExit) as exc:
        parse_run_args(argv)
    assert exc.value.code == 2


def test_invalid_period_returns_2_before_data_collection(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    code = main(["--start-date", "2015-01-01", "--no-fetch"], storage=mock_storage())
    assert code == 2
    out = capsys.readouterr().out
    assert "기간 오류" in out
    assert not (tmp_path / "logs" / "sim.pid").exists()
