# focus_judge

An agent that looks at one TEM image and says if the focus is good enough to go on.

It is a coarse check. On the EDMORE twin with gemma4:31b and gold on holey carbon, it called images within 200 nm of focus good and images 3 um out bad. Between 600 nm and 1.5 um it was right on some images and wrong on others. To focus to 50 nm, use tem_autofocus. To measure the defocus, use measure_defocus.
