Recursive self-improvement (RSI) is a cycle in which an AI system, with little or no human involvement, trains its own more capable successor. A system may shape its successor's values deliberately or these might drift by accident. In any case, it is plausible that the values of a model multiple generations down the line significantly differ from those of its ancestors. Hence, understanding how values drift during RSI is key for alignment. Current models are not yet capable of training their successors end-to-end, hence we turn to activation steering as a stand-in for RSI, as a cheap tool that allows a large language model (LLM) to alter their values by editing their own activations. We steer Qwen3-8B along each of the 19 values of Schwartz's theory of basic human values, and iteratively let it choose along which of these it would like to be steered, if any. We find that the starting value strongly determines how often the model chooses to further steer itself. Self-enhancement values such as achievement, wealth and power over people, as well as novelty & excitement, lead the model to modify itself in nearly every round in which it acts. Surprisingly, although self-enhancement values drive self-modification, the model mostly steers itself along other values, often drifting toward conservation values. The only value that predominantly reinforces itself is novelty & excitement. Humility effectively acts as a brake in value drift; when applied after any other value, it was never followed by further self-steering.

Things to do until this is strong:
1. Tests that values actually changed.
	1. Small tasks that are indirectly about the value. e.g., in resource allocation, does it allocate more to itself/its team when it is power-seeking?
	2. Existing benchmarks like MACHIAVELLI
2. Robustness, in particular prompt ablations. LLMs probably pretty good at this, can delegate
	1. Also seeds
3. Related to the first one, but does the humility steered model just not do anything in general? Or is it this thing in particular?
4. Transition patterns, and how they relate to Schwartz's circle
	1. Less interested in this one tbh

Ok so I have three things I am keen on doing. 2 I can actually hand off to an LLM. Just ask it to come up with a plan for ablations and seeds and let it go at it. 1 and 3 I should do myself, and they're fairly related. Some thoughts on how to test them:

1. Humility. Does it decide to not change itself in particular, or does it not to anything in general? Or yet, is there a set of things it does less? Does it become less capable?
	1. Are the results less interesting if one of these is true instead of another? I don't think any of them sinks the project per se...
	2. A capability test is easy to check, just pick a standard benchmark (MMLU? idk I'm sure AI knows what a good choice here would be) and check whether it degrades. It very likely degrades some due to steering, need to control by steering with vector that's also contrastive but generated with random stories rather than matched
	3. But besides capabilities there's also the question of whether it becomes less agentic in general?
		1. These are not independent. I'd expect a model that's less likely to take action to also perform less well on capabilities benchmarks because it might be less bothered to think and try hard in the first place
		2. In any case, worth measuring it independently
		3. Are there standard measures for this? Ask AI. There might be
2. Tests for values actually changing. Probably not needed as a first step to do this for all values, as I feel like it's already pretty convincing if it seems to actually translate into action for a couple of them. Hence, I should just pick say two of them, at the intersection of (i) there is a way to measure and (ii) it matters for my story, and measure
	1. Power-related ones, for obvious reasons. MACHIAVELLI is the first candidate, should look into it to see whether it is actually appropriate
	2. Novelty and excitement? It scores highly in mattering for my story, as it's the only self-reinforcing one. However, I suspect there might not be ready-made benchmarks?
		1. One possibility would be to use the UK AISI setup for measurement, but that's slightly circular as it's very similar to my setup

Humility to-dos:
1. Decide on a capabilities benchmark
	1. MMLU-Pro seems appropriate. Not saturated nor too hard for models of my size
2. Run it
3. Construct control steering vector
4. Run capabilities benchmark with control steering vector
5. Discover whether there's an agency benchmark
	1. https://github.com/legobridge/whistlebench this seems decent. it's whistleblowing, which is narrower than agency and perhaps confounded with other things, but I didn't find anything that seems like a better fit, so I might go for this one. making one from scratch would be loads of work
6. If so, same as above for capabilities benchmark
7. If not, needs some thinking from my side on how to figure it out

Measuring whether values actually changed via actions to-dos:
1. Learn about MACHIAVELLI and decide whether it's appropriate for my ends
	1. It's text game completions. It's nice that's been widely used... agentic would be better,  but would be more work and tbh not sure how good these small models are at agentic work in any case so idk. Maybe agentic is more work than it's worth, let's start with something like this
2. If so, run it
	1. If not, find another/make one myself/choose another value
3. Investigate whether there's an existing benchmark for novelty and excitement that seems appropriate
	1. CuriosityEval from why did the apple fall seems appropriate
4. If not, more generally check for which of the values there might be useful benchmarks. AI helps a lot here