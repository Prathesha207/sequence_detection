# Installing in ONE environment

Everything (object detection, training, inference) runs in one Python environment.

Needs: Windows, an NVIDIA GPU (8 GB or more) with a current driver, Miniconda or Anaconda, git, and about 30 GB of
free disk (about 6 GB for the environment, about 20 GB of model weights).

## 1. Create the environment

From the folder where `environment_one.yml` is:

```bat
conda env create -f environment_one.yml
conda activate sop_one
```

## 2. Install SAM 2 (it needs torch first)

```bat
set SAM2_BUILD_CUDA=0
pip install --no-build-isolation "git+https://github.com/facebookresearch/sam2.git"
```

## 3. Fix OpenCV (required)

mediapipe pulls in a second OpenCV (`opencv-contrib-python` 5.x), which replaces the tested 4.13. Remove it:

```bat
pip uninstall -y opencv-contrib-python
pip install --force-reinstall --no-deps opencv-python==4.13.0.92
```

## 4. Install the package

```bat
pip install --no-deps sop_sequence-1.0.15-py3-none-any.whl
```

## 5. Allow SAM 3 (once)

`facebook/sam3` is gated: accept its licence at https://huggingface.co/facebook/sam3, then:

```bat
hf auth login
```

## 6. Download the models (optional)

They download by themselves the first time they are used. To fetch them all now instead:

```bat
python download_models.py
```

After that everything also runs offline (`set HF_HUB_OFFLINE=1`).

## 7. Check the install

```bat
python -c "import sop_sequence; print(sop_sequence.check_setup()['message'])"
```

Expected: `object detection ready`.

## Your config.json

The wheel has no config file inside. Keep `config.json` in your own project, set `sam2_folder` to the folder for the
SAM 2 files, and give the config's path to the calls:

```python
import sop_sequence
CONFIG = "D:/app/config.json"                       # any folder

sop_sequence.check_setup(config=CONFIG)
sop_sequence.train(input="good.mp4", prompt=sop, model_dir="D:/models/box", config=CONFIG)
```

```json
{"detection": {"sam2_folder": "C:/sop_models/sam2"}}
```

SAM 2 is downloaded into that folder the first time. Any other setting you leave out keeps its default.

## If something goes wrong

| Problem | Fix |
|---|---|
| `CUDA False` | Update the NVIDIA driver (CUDA 12.8 needs driver 570 or newer). |
| `cv2` prints 5.x | Repeat step 3. |
| `No module named sam2` | Repeat step 2 inside `conda activate sop_one`. |
| `401` / `gated repo` for `facebook/sam3` | Step 5: accept the licence and log in. |
| "A model file could not be loaded or downloaded" | Check the internet connection, then start again. |
