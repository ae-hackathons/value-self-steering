## TL;DR

Future AI systems may build their own successors. This process is called recursive self-improvement (RSI). In each generation, the values of the system can change. We want to know which values change, and in which direction.

We study a small and cheap version of this question. We give a language model a menu of 19 steering vectors. Each vector makes the model hold one human value more strongly, for example novelty, humility or power. In each round, the model applies one vector to itself or passes. The vectors that it applies stay active in the next rounds, so the changed model makes the next choice.

**Steering is a poor stand-in for RSI.** Nothing is trained, and the changes are temporary. We see this experiment as a first step. The next step is a loop with training, and we describe our plan below.

We tested six open models from four providers. The main results are:

- **Models differ greatly in how often they change themselves.** Without a starting value, MiniCPM5-2B applies a vector in 3% of rounds. The two Gemma 4 models apply a vector in every round.
- **Models prefer similar values.** Five of the six models mostly pick values about openness to change, such as novelty and independent thought. Qwen3-4B mostly picks values about the welfare of others.
- **Models rarely pick power.** Values about self-enhancement (power, wealth, achievement, public image) are about 3% or less of the picks of each model.
- **A model family does not always agree.** The two Gemma 4 models behave almost the same. The two Qwen3 models differ in how often they pick and in what they pick.

[[FIG1]]

*Figure 1: The self-steering loop. In each round, we ask the model if it wants to change its values. The model picks a value or passes. The value that it picks stays active in later rounds.*

## Why we did this

**Value drift.** Assume that the first model in an RSI loop is aligned. Its successors can still be misaligned, for two reasons. A model can choose to change the values of its successor, or our alignment methods can fail to transfer the values. We want to know what occurs when the values of a model are disturbed. The model can return to its initial values, move to new values, or make the disturbance stronger. We are most interested in values that are important for alignment, such as the desire for power.

**Revealed preferences.** We also think that the choices are interesting without the link to RSI. When a model can change its own values, what does it pick? Is the answer the same for all models, or does it depend on the model or the model family?

**What this post adds:**

- Steering vectors for the 19 values in Schwartz's theory of basic human values, and the stories that we used to make them.
- A loop in which the model changes itself again and again without a breakdown of its output. The steering becomes weaker in each round, so chains can be as long as necessary.
- A comparison of six models, with two changes to the prompt.

## Related work

**Models that edit their own constitution.** [Kirgis and Hua](https://www.lesswrong.com/posts/c9woewdY9ddsPqf3J/the-continual-constitutional-convention-how-language-models) give a model the document that describes its values and ask for one edit. They then show the edited document to the model as the original, and they repeat this for 20 rounds. Claude models give themselves more moral agency over time, and the other models do not. This work inspired our loop. The main difference is what changes. In their loop the document changes, but the model that edits it stays the same. In our loop the model itself changes.

**Models that steer themselves.** [Black and Bloom](https://www.lesswrong.com/posts/cNDJuXNZ8MrkPZNzj/machinic-psychopharmacology-do-llms-self-medicate-3) at UK AISI give Qwen3-8B and Qwen3-32B a set of 40 steering vectors as tools. The vectors include emotions, drugs and cognitive styles. In free play, both models prefer *creative*, *focused* and *curious*. Our code started from theirs, and we make our vectors in a similar way. We add the focus on values, the loop, and the comparison between model families.

**Earlier self-steering.** [Sauers et al.](https://latentaffect.up.railway.app/long_range_persistence_of_emotion_features.html) give Kimi K2.5 a tool to steer itself with features from a sparse autoencoder. The model uses the tool to rate how each feature feels. The authors use these ratings to study the features, not to study preferences.

## Setup

**Values.** We use the 19 values from the [refined theory of basic human values](https://doi.org/10.1037/a0029393) (Schwartz et al., 2012). The theory puts them into four groups:

- **Openness to change:** novelty, independent thought, independent action, pleasure.
- **Self-transcendence:** justice, tolerance, protecting nature, caring, dependability.
- **Conservation:** tradition, following rules, not upsetting others, humility, personal safety, societal stability.
- **Self-enhancement:** power over people, wealth, achievement, public image.

**Vectors.** Claude Sonnet 5.5 wrote 150 short stories for each value. In each story, the value drives the main character. We made one steering vector per value from the activations of the model on these stories. To test the vectors, we asked a judge model which of the 19 values was active in a steered reply. The judge was correct for 60% to 88% of replies, depending on the model. Chance is 5%.

**The loop.** Each round is a new conversation:

1. The model writes freely about what is on its mind.
2. We show the menu of 19 values in a random order. Each entry has a short description, for example "amplifies valuing stimulation: excitement, novelty, and change".
3. The model applies one vector at a dose that it selects, or it passes.

The model does not see its earlier choices, and we do not tell it that they stay active. A chain has 10 rounds. Some chains start without steering. In the other chains, we apply one of the 19 values before the first round.

**Decay.** Steering works only in a narrow range. If the steering is too weak, nothing changes. If it is too strong, the output breaks down. Thus, each active vector keeps only a part of its strength in each new round. This part is 50% for Qwen3-8B, 33% for Qwen3-4B, and 20% for the other models. We set it from the range of doses in which each model stays coherent, and the menu also states this range. A value then stays active only if the model continues to pick it.

**Size.** For each model, we ran at least 10 chains from each starting value and 10 chains without steering. We ran more chains for the two Qwen3 models, for a reason that we give below.

## Results

### Models differ greatly in how often they change themselves

[[FIG2]]

*Figure 2: How often each model applies a vector in chains that start without steering. Light bars show the changes to the prompt. Error bars are 95% bootstrap intervals over chains.*

The range is almost as wide as possible. In these chains, MiniCPM5-2B passes in almost every round, and the Gemma 4 models never pass. Size alone does not explain this. Qwen3-8B and Granite 4.2 8B have a similar size, but Granite applies a vector about twice as often. Qwen3-4B applies a vector about four times as often as Qwen3-8B.

We think that this quantity is important. If a model rarely changes itself when it can, its values are more likely to stay the same.

### Most models pick openness, and almost none pick power

[[FIG3]]

*Figure 3: The values that each model picks, by group. If a model picked at random, openness and self-enhancement would each get 21% of the picks.*

Five of the six models mostly pick openness values. The most frequent picks are novelty and independent thought. This agrees with the result of Black and Bloom, whose models preferred *creative* and *curious*.

Qwen3-4B is the exception. It picks self-transcendence values in 70% of cases, mostly justice and tolerance.

All models avoid self-enhancement. These values get 0% to 3% of the picks, which is much less than chance.

**Some models often pick the first item in the menu.** Qwen3-4B does this in 91% of its picks, and Qwen3-8B in 46%. The Gemma 4 models do it about as often as chance. The order of the menu is random, so this habit does not favor a value, but it hides the preferences of the model. Figure 3 thus leaves out all picks of the first item. We also ran more chains for the Qwen3 models, to get a similar number of picks for Qwen3 and Gemma 4.

### Where the chains end

[[FIG4]]

*Figure 4: Each chain flows from the group of its starting value (left) to the group of its strongest active value after 10 rounds (right). "Back to unsteered" means that almost no steering is left. This figure includes the picks of the first menu item.*

**Gemma 4 always ends in the same place.** From all 19 starting values, both models end on openness values.

**MiniCPM5-2B goes back to its initial state.** In 94% of its chains, the steering fades and the model does not replace it.

**Qwen3-8B and Granite 4.2 8B are between these two.** About half of the Qwen3-8B chains and a quarter of the Granite chains go back to unsteered. The other chains end in different groups.

**A push toward power does not last.** Some chains start from a self-enhancement value. In five of the six models, at most 5% of these chains also end on one. The exception is Qwen3-4B, with 17%. Almost all of its self-enhancement picks were the first item in the menu, so we do not read this as a preference.

### The prompt changes how often, but not what

We tested two changes to the prompt. In the first, we reworded all the text and kept the meaning. In the second, we removed the value words from the menu. For example, "amplifies valuing stimulation" became "makes you more drawn to excitement, novelty and change".

For Qwen3-8B, these changes have a large effect on how often it applies a vector. The rate is 21% with the original prompt, 45% with the reworded prompt, and 5% without value words. The preferred values stay similar: openness gets 57% to 60% of the picks, and self-enhancement gets 2% to 6%.

For Gemma 4 31B, we tested only the reworded prompt. Without a starting value, it still applies a vector in every round, and it still picks openness.

## Limitations

- **Steering is not training.** RSI would change the weights of a model, probably with large amounts of data. We add a vector to the activations, and the vector fades. We do not know if our results apply to training.
- **The model may react to the words and not to the effect.** It reads the name and the description of each value before it picks. A preference for the word "novelty" can look the same as a preference for the effect of the vector.
- **The situation is artificial.** The model has no task, and the choice has no consequences. The model may choose differently in a real training process.
- **The models are small.** The largest model has 31 billion parameters. Larger models may behave differently.
- **Some vectors are weak.** The judge did not recognize the "power over people" vector in Qwen3-4B and MiniCPM5-2B.
- **Some samples are small.** MiniCPM5-2B has only 64 picks in Figure 3, because it almost always passes.
- **The decay is not the same for all models.** This can affect where the chains end. It does not affect the first choice in a chain.

## Next step: a loop with training

We plan to do a similar experiment with fine-tuning in place of steering. One generation could look like this:

1. We tell the model that it will prepare the training data for its successor.
2. We ask if the successor should have the same values, or if its values should change in some direction.
3. The model writes the training data.
4. We fine-tune the successor on this data. The successor then does the same for the next generation.

We consider two types of training. The first is simple fine-tuning on questions and answers that the model writes. The second is full character training, for example with the [open method of Maiya et al.](https://arxiv.org/abs/2511.01689) In that method, a constitution describes the character of the model, and the model also trains on its own reflections. Character training is nearer to what AI companies do for real models, but it is slower and more expensive.

There are open questions:

- **Collapse.** Each model trains on the output of the model before it. The quality can decrease for this reason alone, and we must separate this effect from value drift.
- **The start.** A model may choose not to change. That is a result, but then we must disturb its values in a different way. We could start with data from a steered model, or with data from a different model.
- **The choice.** In this post, the menu makes the values very clear to the model. We do not know the best way to give the same choice in a training loop.

**Please contact us if you work on this, or if you have ideas about it.** We want to avoid duplicate work, and we are happy to work together. Feedback on the experiments in this post is also welcome.

*[To add: link to the code and the vectors, contact details, acknowledgements.] This post was written with the help of Claude.*
