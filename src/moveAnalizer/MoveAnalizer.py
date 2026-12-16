from __future__ import annotations

import chess
import numpy as np

class MoveAnalizer:
    BOARD_GRID_SIZE = 8
    TOP_RANK_INDEX = 7
    PROMOTION_PIECES = (
        chess.QUEEN,
        chess.ROOK,
        chess.BISHOP,
        chess.KNIGHT,
    )

    def __init__(self, initial_occupancy = None):
        self._board = chess.Board()
        self._moves: list[str] = []
        self._previous_occupancy = None
        self._board_before_last_move: chess.Board | None = None

        if initial_occupancy is not None:
            self._validate_occupancy(initial_occupancy)
            self._previous_occupancy = initial_occupancy.astype(bool).copy()

    @classmethod
    def _validate_occupancy(cls, occupancy):
        expected_shape = (cls.BOARD_GRID_SIZE, cls.BOARD_GRID_SIZE)
        if not isinstance(occupancy, np.ndarray) or occupancy.shape != expected_shape:
            raise ValueError()

    @classmethod
    def _board_occupancy(cls, board):
        occupancy = np.zeros(
            (cls.BOARD_GRID_SIZE, cls.BOARD_GRID_SIZE),
            dtype=bool,
        )
        for square in board.piece_map():
            row = cls.TOP_RANK_INDEX - chess.square_rank(square)
            col = chess.square_file(square)
            occupancy[row, col] = True
        return occupancy

    @classmethod
    def _find_legal_move(cls, board, occupancy):
        legal_moves = list(board.legal_moves)
        legal_moves.sort(
            key=lambda move: (
                cls.PROMOTION_PIECES.index(move.promotion)
                if move.promotion in cls.PROMOTION_PIECES
                else -1
            )
        )
        for move in legal_moves:
            candidate_board = board.copy(stack=False)
            candidate_board.push(move)
            if np.array_equal(cls._board_occupancy(candidate_board), occupancy):
                return move

        return None

    def next_move(self, occupancy):
        self._validate_occupancy(occupancy)
        current = occupancy.astype(bool)

        if self._previous_occupancy is None:
            self._previous_occupancy = current.copy()
            return False

        if np.array_equal(current, self._previous_occupancy):
            return False

        move = self._find_legal_move(self._board, current)
        if move is not None:
            self._board_before_last_move = self._board.copy()
            self._board.push(move)
            self._moves.append(move.uci())
            self._previous_occupancy = current.copy()
            return True

        if self._board_before_last_move is None:
            return False

        move = self._find_legal_move(self._board_before_last_move, current)
        if move is None:
            return False

        board_before_last_move = self._board_before_last_move
        self._board = board_before_last_move.copy()
        self._board.push(move)
        self._moves[-1] = move.uci()
        self._previous_occupancy = current.copy()
        return True

    def is_checkmate(self):
        return self._board.is_checkmate()

    def moves(self):
        return list(self._moves)

    def get_moves(self):
        return list(self._moves)

    def fen(self):
        return self._board.fen()