# PyTorch handbook

Learn to select values from a tensor, average observations of different lengths, and train a small model. Each lesson has a Jupyter notebook where you can change the inputs and inspect the result. You write one function per lesson and check it with pytest.

## Start

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and open a terminal in the handbook folder. Launch JupyterLab and the first lesson with one command.

```sh
uv run --group notebooks jupyter lab notebooks/ex01_select_scores.ipynb
```

In VS Code, you can instead run `uv sync --group notebooks`, open the notebook, and choose this repo’s `.venv` under **Select Kernel → Python Environments**. VS Code needs the Python and Jupyter extensions. If a Mac terminal reports `x86_64` when you run `uname -m` on Apple silicon, use a native terminal that reports `arm64` for setup.

| Lesson | Explore in Jupyter | Write the function | Lecture |
| --- | --- | --- | --- |
| 01 · Select a score | [Look up the score for each observed word](notebooks/ex01_select_scores.ipynb) | [select_scores](exercises/ex01_select_scores.py) | [Slides](slides/ex01_select_scores.pdf) |
| 02 · Average valid scores | [See how the answer changes when each sentence gets an equal vote](notebooks/ex02_masked_mean.ipynb) | [masked_means](exercises/ex02_masked_mean.py) | [Slides](slides/ex02_masked_mean.pdf) |
| 03 · Train a linear model | [Predict a parameter update and inspect its gradient](notebooks/ex03_train_regressor.ipynb) | [train_regressor](exercises/ex03_train_regressor.py) | [Slides](slides/ex03_train_regressor.pdf) |

Predict the output before running a cell. Change an input and run it again. When you reach the exercise, read the example at the top of the starter and [check your prediction](warmups.md). The final notebook cell calls your function. Edit and save the corresponding `.py` file, then rerun that cell to see the change.

From another terminal in the repo, run `uv run pytest -v tests/test_ex01_select_scores.py` to check the first exercise. Run `uv run pytest` to check your progress across the handbook. It stops at the first unfinished or failing check. [Worked solutions](solutions/) are available after your attempt.

## Hardware

The notebooks and tests run on a laptop CPU. The largest model in the exercises fits a few weights on a few examples. Everything runs locally after the Python packages download. On Apple silicon, use native arm64 Python 3.11 or newer and macOS 14 or newer for the locked Mac build.

For an optional GPU experiment, run this cell. `mps` is PyTorch’s name for the Apple GPU backend. Keep the exercises on CPU, including their double-precision checks.

```python
import torch

if torch.backends.mps.is_available():
    x = torch.tensor([2.0, 3.0], device="mps")
    print((x * x).cpu())  # tensor([4., 9.])
```

[PyTorch on Apple silicon](https://developer.apple.com/metal/pytorch/) · [PyTorch basics](https://docs.pytorch.org/tutorials/beginner/basics/intro.html)

## Rebuild the slides

The editable lectures are in [slides/source](slides/source/). Run `uv run --script slides/build.py` to regenerate the PDFs.
