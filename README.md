# Real-Time Rock-Paper-Scissors with Classical Pattern Recognition

A webcam Rock-Paper-Scissors game. The player's gesture is recognized with
classical pattern recognition (no deep learning):

grayscale -> resize 64x64 -> standardize -> flatten (4096 features) -> PCA (50) -> KNN (K=3, Euclidean)

## Files
- `train.py`   - loads the data, trains PCA + KNN, prints the evaluation, saves `model.pkl`
- `game.py`    - the real-time game (OpenCV window)
- `capture.py` - small helper to record my own labeled webcam images
- `model.pkl`  - the trained PCA + KNN

## How to run
1. `pip install -r requirements.txt`
2. Download Laurence Moroney's Rock-Paper-Scissors dataset (train: `rps.zip`, test: `rps-test-set.zip`)
   and extract both into `dataset/` (giving `dataset/rps` and `dataset/rps-test-set`).
3. Record webcam images with `python capture.py` (R / P / S keys). Set `SPLIT = "train"` first,
   then `SPLIT = "test"`. They are saved to `dataset/webcam-train` and `dataset/webcam-test`.
4. `python train.py` (retrains and writes `model.pkl`)
5. `python game.py` - SPACE plays a round, R resets the score, ESC quits.

To just play, steps 1 and 5 are enough, because `model.pkl` is included.

## Results (measured, not preset)
- Public dataset only: about 61% on the public test set (2,520 train / 372 test images).
- On my webcam, a model trained only on the public images scored 37%.
  The public images are CGI hands on a white background, so there is a large domain gap.
- Adding my own webcam images (330 train images) to the public set gave about 85% on
  75 webcam test images captured in the same setup. This is probably optimistic, because
  the test images were captured right after the training images.
- In the live game (25 rounds), about 22 were recognized correctly.
  A short "HOLD" pause after the countdown fixed most mistakes, because the hand
  is otherwise still moving when the picture is taken.

## Limitations
- Works best in the setup it was trained in: same camera, lighting, plain background, hand
  upright and filling most of the box. In a different room, re-record some images and retrain.
- Raw-pixel features are sensitive to background, lighting and hand position (domain shift).
- Small test sets, so the accuracy numbers are rough.
- Only three gestures.