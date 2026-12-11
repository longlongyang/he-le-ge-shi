"""Offscreen Qt and inputs for the standalone auto-player checks under pytest."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PyQt6.QtWidgets import QApplication


@pytest.fixture(scope="session")
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture(scope="module")
def board(qapp):
    from vision.detector import BoardGrid

    return BoardGrid(x0=520, y0=160, x1=900, y1=768, outer_box=(508, 148, 404, 632))


@pytest.fixture(scope="module")
def original_solution():
    from solver import solve_board
    from tests.test_solver import SCREENSHOT_BOARD

    return solve_board(SCREENSHOT_BOARD, time_limit_ms=600)


@pytest.fixture
def moves(original_solution):
    return original_solution.moves


@pytest.fixture
def expected_score(original_solution):
    return original_solution.projected_total
