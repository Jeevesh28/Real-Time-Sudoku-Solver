# Live Sudoku Solver

Point a webcam at a printed Sudoku and get the solved grid. The pipeline finds the puzzle in the frame with OpenCV, reads each cell with a CNN trained on MNIST, and fills in the blanks with a backtracking solver.

**Stack:** Python · OpenCV · TensorFlow / Keras · NumPy

---

## Pipeline

**1. Find the grid** (`mainTestWebcam.py`). Each webcam frame is converted to grayscale, smoothed with a bilateral filter, and binarized with Gaussian adaptive thresholding, which copes with uneven lighting. The largest four-cornered contour is taken as the puzzle, and the overlay shows *"Detected :)"* when one is found.

**2. Straighten it.** On pressing **C**, the four corners are reordered consistently and a perspective transform (`cv2.warpPerspective`) maps the tilted grid to a flat, square image.

**3. Split into cells.** The square is cut into 81 cells, and each is cropped and resized for the classifier. Cell crops are saved to `finalGrid/` for inspection.

**4. Recognize digits.** Each cell is converted to grayscale, normalized, and passed to a CNN trained on MNIST (`Models/digitRecogniser.h5`). A digit is accepted only if the model's confidence exceeds **0.95**; anything less is treated as an empty cell. That threshold is what separates blanks from digits without a separate blank-cell detector. The training script, `Models/kerasModel.py`, defines a CNN with three 3x3 convolutional layers (32, 64, 64 filters), max pooling and dense layers, trained for 10 epochs with Adam.

**5. Solve** (`backtrackingAlgo.py`). Recursive backtracking: find an empty cell, try digits 1 to 9 that don't conflict with the row, column or 3x3 box, recurse, and undo on a dead end.

## Results

| Recognized digits |
|:--:|
| <img src="Images/savedDigits.png" width="900"> |

| Input | Output |
|:--:|:--:|
| <img src="Images/Input.png" width="420"> | <img src="Images/Output.png" width="420"> |

## Quick start

```bash
pip install opencv-python tensorflow keras numpy
python mainTestWebcam.py      # press C to capture once the grid is detected, Q to quit
```

To retrain the digit classifier, run `python Models/kerasModel.py`, which saves a new `digitRecogniser.h5`.

## Repository layout

```
mainTestWebcam.py         capture, grid detection, warp, cell extraction, prediction
backtrackingAlgo.py       backtracking solver and board printing
Models/kerasModel.py      CNN definition and MNIST training
Models/digitRecogniser.h5 trained weights
finalGrid/                saved cell crops from the last capture
Images/                   README figures
```

## Limitations

- **MNIST is handwritten; Sudoku digits are printed.** The domain gap causes occasional misreads, and a single wrong digit can make the puzzle unsolvable. Fine-tuning on printed digits (or a font-rendered dataset) would fix most of these.
- **Backtracking is exponential in the worst case** (O(9<sup>k</sup>) for k empty cells). It's fast on typical puzzles; constraint propagation, as in [Peter Norvig's solver](http://norvig.com/sudoku.html), would handle hard ones far better.
