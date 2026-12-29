# Schedule compact FP4 panels near large row boundaries

Estimate the probability of a short final panel under uniform top-k routing. Use a single compact grid only when the packed reduction dimension fits one copy stripe and the expected tail work can fill a wave. Keep the existing two-grid vote for smaller problems. Use the same copy budget for the payload and scales.

The estimate is a launch hint. The actual expert row count determines masking, pairing and the row extent of each matrix operation. Uneven peer counts still participate in publication and release. The kernel does not inspect future requests.

Compare fixed and padded calls, hot routes, masked rows, replay and a zero-input peer with `tests/test_fp4_panels.py`. The estimate does not guarantee a speedup for skewed loads.
