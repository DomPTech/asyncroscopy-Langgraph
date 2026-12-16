# check_defocus

A skill for the coordinator agent. It measures the defocus a second time with measure_defocus and accepts the first value only when the two agree within agree_m (50 nm by default). Use it after a measurement whose result a workflow will act on. It costs one more measure_defocus run and a few model turns.
