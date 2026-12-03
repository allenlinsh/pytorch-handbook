# Check your prediction

Choose the exercise and open the question you just tried. Each answer walks through that example by hand.

## Exercise 00a

<details>
<summary>Starter · Which readings come from column 1?</summary>

Column 1 contains 250 and 125 milliseconds. In seconds those are 0.25 and 0.125. Keeping one column for each of two rows gives `[[0.25], [0.125]]`, with shape `(2, 1)` and dtype `float32`.

</details>

<details>
<summary>Slides · What changes when you select row 1 with a slice?</summary>

Both selections double the values 7 and 9. The slice `sizes[1:2]` preserves the row dimension, giving `[[14., 18.]]` with shape `(1, 2)`. The integer index `sizes[1]` gives `[14., 18.]` with shape `(2,)`.

</details>

## Exercise 00b

<details>
<summary>Starter · Which readings are above their own row’s average?</summary>

The means of `[2, 8]` and `[10, 10]` are 5 and 10. Subtract the corresponding mean to get `[[-3, 3], [0, 0]]`. Only 8 was strictly above its row mean, so the mask is `[[False, True], [False, False]]`.

</details>

<details>
<summary>Slides · Which cells are above the means of the two rows?</summary>

The means of `[1, 4, 7]` and `[8, 8, 2]` are 4 and 6. Keeping the reduced axis gives the means shape `(2, 1)`. The resulting mask is `[[False, False, True], [True, True, False]]`.

</details>

## Exercise 01

<details>
<summary>Starter · What are the two selected scores and the result shape?</summary>

The result is `[[4, 2]]` with shape `(1, 2)`. At the first position, ID 0 selects 4 from `[4, 1, 9]`. At the second, ID 2 selects 2 from `[8, 7, 2]`. Both positions belong to one example.

</details>

<details>
<summary>Slides · What if two sentences each contain one word?</summary>

The result is `[[3.0], [2.0]]` with shape `(2, 1)`. ID 2 selects the third score from each sentence’s own row. Each sentence still has one position.

</details>

## Exercise 02

<details>
<summary>Starter · Do four words and two sentences give the same mean?</summary>

The four words give `(2 + 4 + 6 + 12) / 4 = 6`. The two sentence means are 4 and 12. Giving each sentence equal weight gives `(4 + 12) / 2 = 8`.

</details>

<details>
<summary>Slides · How do you average readings from sensors A, B, and C?</summary>

The three readings give `(3 + 9 + 15) / 3 = 9 ms`. A averages 6 ms, B averages 15 ms, and C reported no readings. The mean across the two reporting sensors is `(6 + 15) / 2 = 10.5 ms`.

</details>

## Exercise 03

<details>
<summary>Starter · What happens to the weight after one update?</summary>

The model predicts `1 × 2 = 2` for a target of 5. The squared error is `(2 − 5)² = 9`. Its gradient with respect to the weight is `2 × (2 − 5) × 2 = −12`. Subtracting the gradient times the learning rate increases the weight to `1 − 0.125 × (−12) = 2.5`. At that weight the prediction is 5.

</details>

<details>
<summary>Slides · What if the previous gradient is still stored?</summary>

The offset starts this step at 1. With the previous gradient cleared, the new gradient is −2 and the update gives `1 − 0.25 × (−2) = 1.5`. If the previous −4 remains, the stored gradient becomes −6. The same step then gives `2.5`.

</details>

## Exercise 04

<details>
<summary>Starter · How likely was fog, and what if both scores increase by 50?</summary>

The scores are 0 and ln(3). Exponentiating them gives weights 1 and 3. Dividing by the total gives probabilities ¼ and ¾. For the recorded fog outcome the log probability is ln(¾), about −0.28768. Adding 50 to both scores multiplies both weights by the same factor, which cancels when you divide by the total.

</details>

<details>
<summary>Slides · What changes after adding 1000 to every score?</summary>

The original weights 2, 1, and 1 give red, green, and blue probabilities ½, ¼, and ¼. The common shift leaves all three probabilities unchanged. Blue has log probability ln(¼), about −1.38629. Two fresh generators with the same seed give the same sequence for identical draws in the same environment.

</details>

## Exercise 05

<details>
<summary>Starter · Which way does the weight move when the target is fixed?</summary>

At weight 1 the prediction is 3. The squared error is (3 − 6)² = 9. Its slope with respect to the weight is 2 × (3 − 6) × 3 = −18. Increasing the weight slightly reduces the loss. Only the model that produced the current prediction should receive a gradient.

</details>

<details>
<summary>Slides · What slope do the two nearby loss values predict?</summary>

Changing the weight from 0.9 to 1.1 changes the loss from 4.84 to 3.24. The slope around 1 is (3.24 − 4.84) / 0.2 = −8. The saved target stays fixed in both evaluations.

</details>

## Exercise 06

<details>
<summary>Starter · Will the next step match if you reload only the weight?</summary>

With the saved momentum buffer, the next buffer is 0.5 × 4 + 0 = 2. The next weight is 2 − 0.25 × 2 = 1.5. With a fresh optimizer the zero gradient gives no movement, so the weight stays at 2. After processing batches 0 and 1, the next index is 2.

</details>

<details>
<summary>Slides · What should the first update after restart produce?</summary>

With the restored buffer the next buffer is 0.5 × (−2) + 2 = 1. Subtracting 0.25 × 1 from 5 gives 4.75. A fresh optimizer uses the gradient 2 alone and gives 4.5. After batch 0 completes, the next batch index is 1.

</details>
