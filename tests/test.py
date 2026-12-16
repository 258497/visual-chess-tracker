import tests.testBoardRecogniser as testBoardRecogniser
import tests.testGameAnalizer as testGameAnalizer
import tests.testMoveAnalizer as testMoveAnalizer

def test():
    result = testBoardRecogniser.test()
    print(f"BoardRecogniser test {result} passed")

    result = testGameAnalizer.test()
    print(f"GameAnalizer test {result} passed")

    result = testMoveAnalizer.test()
    print(f"MoveAnalizer test {result} passed")

if __name__ == "__main__":
    test()