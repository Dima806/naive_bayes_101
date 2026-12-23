# Naive Bayes 101: The Wrong Model That Refuses to Lose

*A classifier built on an assumption that is false on almost every real dataset still flags spam at 98.6 percent and trains in a single pass over the data, then turns around and tells you a message is 99.99 percent spam when it has no business being that sure.*

For about a decade, the thing standing between your inbox and a flood of pills, prizes, and unclaimed inheritances was a model that, on paper, should not have worked. It assumes that every word in an email is independent of every other word once you know whether the email is spam. That is plainly false. Seeing the word "san" makes "francisco" far more likely, not equally likely. Yet the model that makes this assumption classified real email well enough to run production spam filters for years, and it did so while training faster than almost anything else you could reach for.

I wanted to understand why a model built on a lie keeps winning, so I built all three common versions of Naive Bayes from scratch in NumPy on a laptop CPU, checked them against scikit-learn down to the ninth decimal place, and then pointed them at a real spam dataset and a few controlled experiments. The short version is that Naive Bayes is one of the most honest teachers in machine learning, because it separates two things that most models let you confuse: **getting the class right and getting the probability right are not the same job, and a model can be excellent at one while being hopeless at the other.**

## From a theorem to a decision

Bayes' theorem tells you how probable a class is once you have seen some evidence. Written for a class `c` and an email `x`, it says the probability of the class given the email is proportional to the probability of the class on its own, times the probability of seeing that email if the class were true. To turn that into a classifier you do the obvious thing: compute that quantity for every class and pick the biggest. The decision falls straight out of the theorem.

The only hard part is the probability of seeing the whole email given the class, because an email is a long list of words and modeling them jointly is intractable. Naive Bayes makes exactly one move to get around this. It assumes the words are independent given the class, so the probability of the whole email becomes the product of the probabilities of its individual words. That one assumption is the "naive" in the name, it is false on real text, and it is the reason everything that follows both works and misbehaves.

## Training is just counting

Here is the part nobody tells you clearly: there is no optimization. No gradient descent, no learning rate, no tuning loop. "Training" a Multinomial Naive Bayes model, the version used for text, is counting how often each word appears in each class and then normalizing. That is the entire algorithm:

```python
counts = np.zeros((n_classes, n_features))
for c in range(n_classes):
    counts[c] = X[y == c].sum(axis=0)          # word frequencies per class
log_prob = np.log(counts + 1) - np.log((counts + 1).sum(axis=1, keepdims=True))
```

The Gaussian version, for continuous features, is just as plain. Instead of word counts it estimates a mean and a variance for each feature inside each class, and that handful of numbers is the whole model. Fit it on two features and you can draw the decision boundary it implies, which is the smooth curve where the two classes become equally probable.

![Gaussian Naive Bayes decision boundary on two features](../outputs/figures/02_gaussian_decision_boundary.png)

*The entire trained model is one mean and one variance per feature per class. Source: author.*

Because training is a single pass with no iteration, it is almost free. On my CPU, fitting a Multinomial model on twenty thousand rows and two hundred features took a few milliseconds. This is also why Naive Bayes updates so cleanly on streaming data: a new batch just adds to the running counts. There is nothing to retrain.

## One unseen word breaks everything

The counting approach has a sharp edge. Suppose a word never appeared in the spam half of your training data. Then the probability of that word given spam is exactly zero, and since the model multiplies word probabilities together, a single zero wipes out the entire prediction. In log space, which is where you actually compute to avoid tiny numbers underflowing, that zero becomes negative infinity and the class is annihilated no matter how damning every other word is.

The fix is older than most of the field and takes one line. Add a small count, usually one, to every word before you normalize, so that nothing is ever exactly zero. This is Laplace smoothing, and it is not an optional refinement. Without it the model does not survive contact with real vocabulary, where test emails are full of words some class never happened to see in training. You can watch a smoothed prediction climb back from the brink as you turn the smoothing strength up from almost nothing.

![Posterior probability as smoothing strength increases](../outputs/figures/02_posterior_vs_alpha.png)

*At near-zero smoothing the prediction is pinned at an extreme by one unseen word. A little smoothing pulls it back. Source: author.*

## The spam filter, rebuilt

With counting and smoothing in hand, the historical application is a short notebook. I took a public set of 5,574 real SMS messages, turned each one into word counts, and trained the from-scratch Multinomial model by tallying. Then I raced it against logistic regression on the same split.

Naive Bayes reached **98.6 percent accuracy and trained roughly five times faster** than logistic regression, which landed at 98.3 percent. The two models are effectively tied on the decision, and the simple one got there in a fraction of the time. That result alone is why Naive Bayes is still a sensible first thing to try on a text problem, long after it stopped being the fashionable choice.

It also hands you something gradient boosting will not: you can read its mind. Because the model is just two frequency tables, the words that push a message toward spam are simply the words whose spam probability most exceeds their ham probability. No explainability library required.

![Words that push a message toward spam](../outputs/figures/03_top_spam_words.png)

*The most spam-indicating words, read straight off the counts. Interpretability comes for free. Source: author.*

## Right decision, wrong probability

Now the part that makes this model worth studying. Look at the probabilities it reports, not the classes it picks.

On an email the model correctly flags as spam, it does not say "about 80 percent spam." It says 0.9999 spam, and then adds a few more nines. Across the test set, **88 percent of all predictions were made with more than 99 percent confidence.** The model is almost never unsure, which would be reassuring if it were calibrated, and alarming once you realize it is not.

![Distribution of predicted spam probabilities](../outputs/figures/04_probability_histogram.png)

*A calibrated model would spread its probabilities out. Naive Bayes dumps nearly everything at 0 and 1. Source: author.*

You can measure how wrong the numbers are with a calibration curve, which asks a simple question: of the messages the model called "70 percent spam," were about 70 percent of them actually spam? A trustworthy model sits on the diagonal. Naive Bayes bows away from it and clusters in the corners, and its log loss, the metric that punishes confident mistakes, is noticeably worse than logistic regression's even though its accuracy is a touch higher.

![Calibration curve for the spam classifier](../outputs/figures/04_calibration_curve.png)

*The diagonal is perfect calibration. Naive Bayes leaves it and piles up at the edges. Source: author.*

The reason is the independence assumption, and you can see it cleanly if you force the worst case. Take a dataset where one feature genuinely decides the class, then paste in exact duplicate copies of that feature. The information has not changed, so the accuracy should not change. But Naive Bayes treats each copy as a fresh, independent vote and counts the same evidence over and over. I added copies one at a time and watched the model's average confidence climb **from 0.80 to 0.99, while its accuracy sat at 0.79 the entire time.**

![Confidence rising with duplicated features while accuracy stays flat](../outputs/figures/04_duplicated_feature.png)

*Each duplicate is counted as independent evidence. Confidence inflates. Accuracy does not move. Source: author.*

That is the whole paradox in one picture. Correlated features, which real data has everywhere, make the probabilities worse without necessarily making the decisions worse. The errors from the false assumption tend to hit every class in a similar direction, so they cancel out when you compare classes and take the largest, which is all a decision needs. They do not cancel out in the raw number, which is what calibration needs. The ranking survives. The probability does not.

## When it wins, and when it loses

If the probabilities are junk, when is this a good trade? Two situations stand out.

The first is scarce data. A model with almost nothing to estimate cannot overfit the way a flexible model can. I generated data with correlated features, which puts Naive Bayes at a modeling disadvantage, and compared the two models as the training set grew. With only twenty training examples, Naive Bayes led, 0.75 to 0.72. Logistic regression, with more parameters to pin down, needed more data before it found its footing, and it did not pull ahead until around 640 examples. There is a genuine crossover, and below it the simple model is the better bet.

![Accuracy versus training set size for both models](../outputs/figures/05_data_efficiency.png)

*Naive Bayes wins when data is scarce. Logistic regression overtakes once it has enough to estimate its weights. Source: author.*

The second is high dimensional, sparse data, which is exactly what bag-of-words text is. Thousands of features, most of them zero in any given example, and a model that trains in one pass stays competitive with far heavier methods at a tiny fraction of the cost.

The failure cases are just as clear. Naive Bayes cannot see interactions between features, because its whole premise is that features act alone. The classic example is XOR, where each feature on its own says nothing about the label and only the combination matters. On raw XOR features my Gaussian model scored 0.61, barely above a coin flip, and no amount of extra data rescues it. Build the interaction term by hand and feed it in, and accuracy jumps to 0.95. The model will use an interaction, it just cannot discover one. Strongly correlated features, as the duplicate experiment showed, are the other place it struggles, by growing ever more overconfident.

## If you need the probabilities, fix them

Suppose you are stuck with Naive Bayes for its speed and data efficiency, but you actually need a usable probability, maybe to set a threshold or to rank by risk. You do not have to abandon the model. You can repair the numbers after the fact.

Isotonic regression fits a monotonic mapping from the model's raw scores to observed frequencies, learned on a held-out slice of data. Because the mapping only ever increases, it cannot reorder anything, so every decision the model made stays exactly the same. On deliberately correlated data, recalibrating this way cut the log loss **from 2.55 to 0.53, while accuracy stayed pinned at 0.723, unchanged to the digit.** The decisions were already good. Only the probabilities needed fixing, and fixing them left the decisions alone.

![Calibration before and after isotonic recalibration](../outputs/figures/06_recalibration.png)

*Recalibration repairs the probabilities and leaves every decision untouched. Source: author.*

## What to take away

Naive Bayes earns its place in a specific set of situations: text and bag-of-words problems, high dimensional sparse features, training sets too small for a flexible model to behave, and any project that needs a fast, interpretable baseline that a heavier model has to beat before it can justify its cost. It is the strong first opponent, not the toy it gets dismissed as.

The rule to carry out of all this is short. Trust its decisions, and do not trust its probabilities. If you need the probabilities to mean something, recalibrate them, which is cheap and leaves the decisions intact. More than any correctly specified model, Naive Bayes shows you that being right and being calibrated are two different achievements, and that a model can get the answer right for entirely the wrong reasons.

The full code, the three from-scratch variants with smoothing, the notebooks, and the figures above are on GitHub.
