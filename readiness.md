# Check your training code on a new batch

Try this in a blank notebook after the exercises, with the worked solutions closed. A classifier assigns two scores to every observation: 0 to class A and a learnable number `b` to class B. Start with `b = ln(3)`. Use float64 so you can check a small change in the loss.

| Record | Observed classes in order |
| --- | --- |
| First | B, B |
| Second | A |
| Third | No observations |

1. Build a padded batch and a Boolean mask. Compute the negative log probability of each observed class. Average over all valid observations.
2. Repeat after adding 1000 to **both** class scores. Predict what should happen before running it.
3. Calculate the derivative of the original mean loss with respect to `b` using autograd. Check it by evaluating the loss at `b + 0.00001` and `b − 0.00001`. Which direction should one small gradient descent step move `b`?
4. Change the averaging rule. First give each nonempty record equal weight. Then include the empty record as a third record whose loss is zero. Report both answers and explain their denominators.

<details>
<summary>Check the values and the update direction</summary>

The normalized probabilities are ¼ for A and ¾ for B. A B observation contributes −ln(¾) ≈ 0.287682. An A contributes −ln(¼) ≈ 1.386294. The three valid observations give a mean loss of about **0.653886**. A common shift in both scores leaves this result unchanged.

The autograd and finite-difference slopes should both be about **+0.0833333**. The model predicts B with probability ¾, while only ⅔ of the observed classes are B. Gradient descent should decrease `b`.

The first record averages 0.287682 and the second averages 1.386294. With two nonempty records their mean is **0.836988**. With the empty record counted as zero the denominator is three and the mean is **0.557992**. Both conventions are computable. Choose the one the task specifies.

</details>

If a common score shift changes your answer, revisit [04 · Categorical scores](notebooks/ex04_categorical_scores.ipynb). If your denominators differ, revisit [02 · Masks and averages](notebooks/ex02_masked_mean.ipynb). If the derivative has the wrong sign, revisit [05 · Fixed targets and gradients](notebooks/ex05_frozen_targets.ipynb).

## Can you reproduce the next update?

Start again at `b = ln(3)`. Use the mean loss over the three valid observations. Take one SGD step with momentum 0.5 and learning rate 0.1. Save a checkpoint. Take one more step and record the new `b`. Restore the checkpoint into a fresh model and optimizer, then repeat that second step. As a control, repeat with only the model weights restored. Predict which run will differ and why. [06 · Resume training](notebooks/ex06_resume_training.ipynb)

<details>
<summary>Check the three runs</summary>

After the first update, `b ≈ 1.090279`. The uninterrupted and fully restored runs should produce exactly the same second update on CPU, giving `b ≈ 1.077936`. Restoring only the weights gives `b ≈ 1.082102`. The fresh optimizer uses the second gradient alone. The restored optimizer also uses half the first gradient.

</details>
