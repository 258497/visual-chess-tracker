from pathlib import Path

from gameAnalizer.GameAnalizer import GameAnalizer

USE_CAMERA = False
VIDEO_FILENAME = "exampleGame.mp4"
FRAME_STEP = 10 

# Press any key to continue to next frame!
'''
TODO LIST

- Implement auto corner detection in BoardRecogniser
- implement voice recognition for pawn promotion

'''

def main() -> None:
    video_path = None if USE_CAMERA else VIDEO_FILENAME

    analyzer = GameAnalizer(
        video_path=video_path,
        frame_step=FRAME_STEP,
    )
    analyzer.run(show_preview=True)


if __name__ == "__main__":
    main()