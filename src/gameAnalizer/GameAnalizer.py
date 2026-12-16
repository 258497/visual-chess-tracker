from pathlib import Path
import chess
import cv2
import numpy as np

from boardRecogniser.BoardRecogniser import BoardRecogniser
from moveAnalizer.MoveAnalizer import MoveAnalizer


class GameAnalizer:
    DEFAULT_CAMERA_INDEX = 0
    DEFAULT_FRAME_STEP = 10
    QUIT_KEY = "q"
    PREVIEW_WINDOW_NAME = "GameAnalizer"
    DEFAULT_OUTPUT_FILE = "output.txt"
    BYTE_MASK = 0xFF
    MIN_FRAME_STEP = 1
    MIN_DIMENSION = 1
    ZERO_COORD = 0.0

    def __init__(
        self,
        video_path=None,
        camera_index=DEFAULT_CAMERA_INDEX,
        frame_step=DEFAULT_FRAME_STEP,
        move_analizer: MoveAnalizer | None = None,
        output_file: str | Path = DEFAULT_OUTPUT_FILE,
    ):
        if frame_step < self.MIN_FRAME_STEP:
            raise ValueError()

        self.source = str(video_path) if video_path is not None else camera_index
        self.frame_step = frame_step
        self.output_path = Path(output_file)
        self._capture = None
        self._move_analizer = move_analizer if move_analizer is not None else MoveAnalizer()

        initial_frame = self._load_initial_frame()
        self._recogniser = BoardRecogniser(initial_frame)

    @staticmethod
    def _format_moves(moves: list[str]) -> str:
        if not moves:
            return ""

        lines = [
            " | ".join(moves[i : i + 2])
            for i in range(0, len(moves), 2)
        ]
        return "\n".join(lines)

    @staticmethod
    def _game_result_header(board: chess.Board) -> str:
        if board.is_checkmate():
            winner = "Black wins" if board.turn == chess.WHITE else "White wins"
            return f"Result: {winner} (checkmate)"

        if board.is_game_over():
            if board.is_stalemate():
                reason = "stalemate"
            elif board.is_insufficient_material():
                reason = "insufficient material"
            elif board.can_claim_threefold_repetition() or board.is_repetition():
                reason = "repetition"
            elif board.is_fifty_moves():
                reason = "fifty-move rule"
            else:
                reason = "draw"
            return f"Result: Draw ({reason})"

        return "Result: Unfinished game (video ended without final result)"

    def _build_game_summary(self, moves: list[str], board: chess.Board) -> str:
        header = self._game_result_header(board)
        formatted_moves = self._format_moves(moves)
        if formatted_moves:
            return f"{header}\n{formatted_moves}"
        return header

    def _save_summary_to_file(self, summary: str) -> None:
        self.output_path.write_text(f"{summary}\n", encoding="utf-8")

    def _load_initial_frame(self):
        capture = cv2.VideoCapture(self.source)
        try:
            if not capture.isOpened():
                raise RuntimeError()
            ok, frame = capture.read()
            if not ok or frame is None or frame.size == 0:
                raise RuntimeError()
            return frame
        finally:
            capture.release()

    def open(self):
        self.close()
        capture = cv2.VideoCapture(self.source)
        if not capture.isOpened():
            raise RuntimeError()
        self._capture = capture

    def close(self):
        if self._capture is not None:
            self._capture.release()
            self._capture = None
        cv2.destroyAllWindows()

    def run(
        self,
        show_preview: bool = False,
        log_changes_only: bool = True,
        show_only_on_change: bool = True,
        wait_on_valid_move: bool = True,
    ):
        self.open()

        results = []
        last_shown_frame: np.ndarray | None = None
        frame_index = 0

        try:
            while self._capture is not None:
                ret, frame = self._capture.read()
                if not ret or frame is None:
                    break

                valid_move = False
                if frame_index % self.frame_step == 0:
                    occupancy = self._recogniser.recognise_board(frame)
                    valid_move = self._move_analizer.next_move(occupancy)
                    results.append((frame_index, occupancy, valid_move))

                    if valid_move:
                        last_shown_frame = frame.copy()

                if show_preview:
                    frame_to_show = last_shown_frame if show_only_on_change else frame
                    if frame_to_show is not None:
                        cv2.imshow(self.PREVIEW_WINDOW_NAME, frame_to_show)

                    if wait_on_valid_move and valid_move and frame_to_show is not None:
                        key = cv2.waitKey(0) & self.BYTE_MASK
                    else:
                        key = cv2.waitKey(1) & self.BYTE_MASK

                    if key == ord(self.QUIT_KEY):
                        break

                frame_index += 1
        finally:
            self.close()

        final_moves = self._move_analizer.moves()
        final_board = chess.Board(self._move_analizer.fen())
        summary = self._build_game_summary(final_moves, final_board)
        self._save_summary_to_file(summary)

        print(f"\nPrzeanalizowano klatek: {len(results)}")
        print(summary)
        return results