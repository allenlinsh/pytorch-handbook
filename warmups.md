# Check your prediction

Choose the exercise and open the question you just tried. Each answer walks through that example by hand.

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
