

import sys
import os


sys.path.insert(0, os.path.dirname(__file__))

from gui import DigitRecognitionApp


def main():
    app = DigitRecognitionApp()
    app.mainloop()


if __name__ == "__main__":
    main()
