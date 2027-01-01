# Can training on real users make a model a better stand-in for one?

Jan 2, 2027 · Apurva Garware

## Motivation

More of the human side of reinforcement learning is now played by models with simulated users and synthetic datasets. Simulated users that use generic models are polite and homogenous, and they under-represent real human behaviors, particularly in high-stakes, tense situations. Models, agents and other AI-native products trained with these simulated users expect to serve someone who does not exist in the real world. If AI takes on more of its own research, that gap in taste and judgment compounds.

My focus is on how we can get models to feel more human in scenarios where they are intended to role-play humans. To do this, I ran an experiment fine-tuning a model on how real people behave, and then evaluated that against a base model to see if it represented a human user better.

## Design

The design is a before-and-after comparison. I took an open model and asked it to play the user in a real conversation between a person and an AI assistant, specifically by creating the next message in an existing conversation. I then fine-tuned the same model on real user conversations and asked it to do the same thing again. A separate model acted as the judge, comparing the simulated message in both, the base and the fine-tuned model, against what the real person wrote. If the hypothesis is right, the fine-tuned model should look more human to the judge than the untuned one.

- **Task.** Given a real human-AI chat, the simulator writes the next message as a human would. An LLM judge is then asked to do three things: tell which of two messages was written by the human and which by the simulated user, tell whether the intent of both is the same, and compare the length of the two messages.
- **Data.** I used [WildChat-1M](https://huggingface.co/datasets/allenai/WildChat-1M) from the Allen Institute for AI, a public dataset of real conversations between people and ChatGPT. I trained on 2,000 conversations and held out 300 for testing, making sure no user appeared in both sets.
- **Models.** The simulator is Inkling 2 Small from Thinking Machines Lab, both untuned and fine-tuned. The judge is GLM 5.3 Flash from Z.ai, chosen because it comes from a different model family than the simulator.
- **Scores.** **Fool rate** is how often the judge mistakes the simulated message for the real one. A score of 50% means it cannot tell the difference between the two, which is a good thing. **Intent match** asks, given the same context, whether the intent of the simulated message matches that of the real user's message. Ideally this would be 100%. **Length ratio** is the length of the simulated messages over the real ones, and ideally would be 1.

## Running it

I ran everything on Fireworks, using their free training offer for open-weights models. The fine-tune was a LoRA adapter (rank 16) trained for 3 epochs over the 2,000 conversations, which came to 750 training steps and took about 32 hours on shared capacity. Both versions of the model (untuned and fine-tuned) then wrote a next message for each of the 300 test conversations, and the judge scored them.

The judge needed the most work. Out of the box, it picked the untuned model's message as the human one 57% of the time. It seemed to expect humans to be articulate, and real users are often terse and abrupt. I wrote instructions for the judge describing how real users write, and I rewrote the intent categories with clear definitions based on real messages. I also labeled 20 messages myself to check the judge, and it agreed with me on 14 of them.

## Results

The hypothesis is validated. Training on real user conversations does in fact make the synthetic user more real, as evidenced by the fool rate: the judge mistook the untuned model for a human 7% of the time, and the fine-tuned model 42% of the time. It also helps the intent get closer to what real users do, with intent match rising from 30% to 45%.

| Score | Untuned | Fine-tuned |
| --- | --- | --- |
| Fool rate | 7.0% ± 2.9 | 41.7% ± 5.6 |
| Intent match | 30.0% ± 5.2 | 44.7% ± 5.6 |
| Length ratio | 2.35 | 0.86 |

These scores are from the 300 test conversations, and each ± is a 95% interval.

There is room to improve. Intent matching still has a way to go, and it is hard to measure given that it is open-ended and subjective. Even my own labels and the judge's disagreed on 6 of 20 messages. Ideally, this would be at 100%, suggesting that the intent of the next message from the fine-tuned simulator matches the intent of the real user 100% of the time.

## Findings and learnings

- **Real user data works, and a little goes a long way.** 2,000 conversations and a small adapter were enough to make the model much harder for the judge to tell apart from a real user.
- **Untuned models are too engaged to be convincing users.** They keep responding thoughtfully to the assistant's last answer, while real people often take what they need and move on to something else.
- **If an AI judge is being used to evaluate the quality of the simulator, it needs to be calibrated carefully.** A generic model can't necessarily discern "human". It needs clear criteria for what is human and labeled examples to support. Surface characteristics like incomplete sentences or broken punctuation to pick real human behavior can be easily gamed -- a simulated user can change the stylistic presentation to appear human. The harder characteristics to discern a real conversation from a simulated one are substance and intent, which are only possible with a large volume of high-quality labeled data.
- **This experiment has limits a reader should know about.** It tests one message at a time and not a full conversation, the judge is a model and not a person, I refined the judge's instructions after seeing early results, and the test conversations come from the same dataset as the training ones.

I intend to keep iterating on this experiment and similar hypotheses. Reach out if you'd like to collaborate.
