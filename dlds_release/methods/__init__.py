"""The methods of the paper, one module each, in the order of the Methods:

  operators      Block-wise interpretation of operators: block profiles and their shuffle test (operator selection), the leading
                 modes of a block, the scalars z and s an output row reads, the action prediction and the partner-geometry
                 (bearing) prediction, each with its circular-shift test
  configuration  Partner geometry and kinematics: each animal's frame, the relative heading and its four groups, chase / flee speeds
  events         Temporal dynamics: behaviour bouts and the gate around them, c_9 pulses, c_15 events, their averages
  decoders       Behavior decoding: leave-one-session-out logistic regression, the greedy-minimum ladder, the session bootstrap
  nulls          Statistical tests: the circular-shift null, the enrichment of labels, the shuffle test, p values
  curves         binned curves and where they cross a level;  angles: vectors, angles, page coordinates

Every function reads: 
1) an operator f or a block B, its coefficients c, 
2) states, x_t, and next_states, x_{t+1},
3) labels, the frames used (mask), 
4) session edges in the pooled arrays (session_bounds) """
