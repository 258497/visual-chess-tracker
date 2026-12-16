from gameAnalizer.GameAnalizer import GameAnalizer

USE_CAMERA = False
VIDEO_FILENAME = "exampleGame.mp4"
FRAME_STEP = 10

'''
TODO LIST

- Implement auto corner detection in BoardRecogniser
- Implement voice recognition for pawn promotion
- Implement test for each file in test folder

'''


def main() -> None:
    video_path = None if USE_CAMERA else VIDEO_FILENAME

    analyzer = GameAnalizer(
        video_path=video_path,
        frame_step=FRAME_STEP,
    )
    analyzer.run(
        show_preview=False,
        wait_on_valid_move=False,
    )


if __name__ == "__main__":
    main()