# IOAI 2026 · Astana practice room

Pick a task, read the [statement](https://github.com/IOAI-official/IOAI-2026) and make a prediction about the simplest approach that will fail. The [GAITE hints](https://github.com/IOAI-official/IOAI-2026/tree/main/GAITE-Contest) use the same six individual tasks. Keep them closed for the first attempt.

## Home1

**[Operation Night Watch](https://github.com/IOAI-official/IOAI-2026/blob/main/At-Home-Round/Home-Task-1.ipynb) · Can you learn 13 new sounds without forgetting 16 old ones?**

First run the original model on held-out old classes. Save those predictions. Freeze the audio encoder and fit a new classifier on features. Track old-class and new-class accuracy separately. A high pooled result can hide a model that now calls an old sound a new one.

<details><summary>Try a controlled comparison</summary>

Use identical splits for a frozen encoder and one with its last block unfrozen. Compare the old examples each run gets wrong. If they mostly flip to new classes, compare the ranges of old and new logits before blaming the encoder.

</details>

## Home2

**[Robot Delivery Academy](https://github.com/IOAI-official/IOAI-2026/blob/main/At-Home-Round/Home-Task-2.ipynb) · What if the robot takes one wrong step?**

Train on observation-action pairs. Hold out complete maps, because consecutive frames from one demonstration can be nearly identical. Report both next-action accuracy and completed deliveries. If accuracy is high but deliveries fail, replay the first wrong turn. Which states does the robot now encounter that it never saw in training?

## Home3

**[The Analytical Language of John Wilkins](https://github.com/IOAI-official/IOAI-2026/blob/main/At-Home-Round/Home-Task-3.ipynb) · Which yes/no question should come first?**

Suppose eight animals are equally likely. One question separates one animal from seven, another splits them four and four. Compute the expected number remaining in each case.

<details><summary>Check the arithmetic</summary>

The first leaves (1 × 1 + 7 × 7) / 8 = 6.25 on average. The second leaves 4. If two animals have identical answers to every remaining question, even perfect splitting cannot separate them. Log such collisions before tuning a search strategy. Compare with Potato below, where the comparisons themselves are uncertain.

</details>

## Task1

**[Find the Order](https://github.com/IOAI-official/IOAI-2026/blob/main/Individual-Contest/1_Find_the_Order/statement.md) · Put a conversation back together.**

A proposed order of [2, 0, 1] against [0, 1, 2] puts two pairs backwards. Only the order of 0 and 1 is right. You keep one third of the score. A duplicate index, however, invalidates the entire order.

Start with a matrix of scores for “turn i comes before turn j”. Compare sorting by row sums with a local search that swaps adjacent turns whenever their pair score improves. Validate the permutation first. If your model predicts a position for each clip, invert that representation to get the list of clip IDs in order.

## Task2

**[Robot Chasing](https://github.com/IOAI-official/IOAI-2026/blob/main/Individual-Contest/2_Robot_Chasing/statement.md) · Six robots, six habits.**

The instruction asks for the same ball in two rooms. In one the ball is immediately to your left. In the other it is across the room. Bag-of-words features alone would predict the same move. Encode offsets relative to the robot and whether each neighboring cell is free. A “place” mission changes targets once the robot is carrying something.

[Run the baseline](baselines.md#robot) and remove the robot identity features. Report the accuracy change for each robot. The contest averages six accuracies, so watch for one policy degrading while the others improve.

## Task3

**[Potato](https://github.com/IOAI-official/IOAI-2026/blob/main/Individual-Contest/3_Potato/statement.md) · A noisy game of twenty questions, with thirty turns.**

If potato beats lamp, which possible answers would have predicted that outcome? In a shared embedding space you could eliminate inconsistent candidates. The actual judge uses a different space. One mistaken elimination might remove the answer on turn one.

[Run the simulator](baselines.md#potato). It reduces the weight of inconsistent candidates and favors early probes that would divide the surviving probability roughly in half. Later it guesses the highest-weight word. Compare both judges before claiming an improvement.

## Task4

**[Double Agent Dilemma](https://github.com/IOAI-official/IOAI-2026/blob/main/Individual-Contest/4_Double_Agent_Dilemma/statement.md) · Check both sides of the condition.**

For each image record four outcomes for the two fixed contest classifiers. Both right, only R right, only V right, both wrong. Only the two middle cases produce the requested disagreement, in different directions. Calculate the success fraction and the size penalty separately. Verify that reloading a saved tensor reproduces the result and that the zip has no enclosing directory.

## Task5

**[Ghost of the Machine](https://github.com/IOAI-official/IOAI-2026/blob/main/Individual-Contest/5_Ghost_of_Machine/statement.md) · How far off is the predicted edit?**

Start by predicting a fixed fraction of each passage length. Compare with a sliding-window detector that scores the text on either side of each potential boundary. Keep offsets in the original characters, including whitespace. A detector that strips newlines can locate the right sentence and still report the wrong index.

<details><summary>Why the mean location can be poor</summary>

Imagine equal evidence for positions 100 and 900. Predicting 500 is far from both. For each candidate output, average the official exponential distance reward over possible true locations, weighted by your confidence. Choose the candidate with the highest expected reward. Compare against the most likely location.

</details>

## Task6

**[IOAI Field](https://github.com/IOAI-official/IOAI-2026/blob/main/Individual-Contest/6_IOAI_Field/statement.md) · A pixel error can be enormous and still teach you very little.**

Start a scoreboard with five columns, one per region. The first I and the background have very different scales. Raw global error mostly tells you about the largest values. Normalize by the scoring scales, and test repeated queries at one coordinate in the final I. That region rewards variation subject to a range check. The rules restrict how randomness is generated. Count parameters before widening a layer, since exceeding 20,260 halves the score.

Task descriptions above are original study notes based on the [IOAI 2026 organizers’ materials](https://github.com/IOAI-official/IOAI-2026), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Baselines are independent practice implementations. No private evaluation data is needed.
