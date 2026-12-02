import pytest

from sevenn.logger import Logger, Singleton


@pytest.fixture
def new_logger(monkeypatch):
    """A Logger of any rank; the process-wide one is back after the test."""
    monkeypatch.setattr(Singleton, '_instances', {})
    return lambda rank: Logger(rank=rank)


@pytest.mark.parametrize('rank', [0, 1])
@pytest.mark.parametrize('error', [RuntimeError('failed'), SystemExit(1)])
def test_logger_does_not_suppress_errors(new_logger, rank, error):
    with pytest.raises(type(error)):
        with new_logger(rank):
            raise error


@pytest.mark.parametrize('rank', [0, 1])
def test_logger_clean_exit(new_logger, rank):
    with new_logger(rank) as logger:
        assert logger.rank == rank
