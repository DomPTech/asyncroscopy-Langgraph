# focus_until_good

An example of a graph with agents in it: take an image, ask focus_judge, and go back through defocus_agent until the judge is content or the limit of 3 corrections is reached.

It needs a language model that can see images. The judge is coarse, so an image it accepts can still be more than 1 um out of focus. For a measured focus without a language model, use tem_autofocus.
