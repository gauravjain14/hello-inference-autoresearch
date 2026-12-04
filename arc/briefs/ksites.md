# Site map: which engine op each hot kernel belongs to

The stack measured the kernels below as the hottest on the GPU. To write kernel tasks for them, its tracer has to know
which Python function of the engine launches each one. You write that map and nothing else:
`arc_kernels/sites.json`, a JSON list of

    {"site": "short name", "ref": "package.module:function" or "package.module:Class.method",
     "family": "gemm | moe | attention | sampling | collective | elementwise | other | region",
     "phase": "weights (GEMM + MoE) | attention | collectives | sampling | elementwise + norms | other kernels",
     "kernels": ["regular expression that matches the GPU kernel's name", ...]}

Hot kernels (seconds per hour of served traffic above their floor):

$CONFLICTS

Pick the function that takes tensors and returns one tensor, and launches the kernel: the smallest one a faster kernel
could replace whole. When that is a method whose object keeps tensors it reads (a projection's weights and scales), name
the method (`package.module:Class.method`) and add `"self": ["weight", "scale"]`: the attributes it reads, in the order a
kernel should take them after the call's own tensors. Read the engine's source to be sure. If other engine files import it by name
(`from x import op`), name the place they call it through instead. A wrong entry is found out: the tracer sees no calls,
or the recorded outputs do not match, and that op gets no task. Cover as many of the kernels as you can; a map for less
than half of the lost time is refused.

Also name regions (family `region`, same fields): functions that run several of these ops and return one tensor, such as a
block or a layer. The stack tries one kernel for a whole region next to one kernel per op, and keeps what measures faster.
A region's `kernels` lists only kernels that no op above covers.

If the engine already has `arc_kernels/sites.json`, keep every entry in it and add entries for the kernels listed above:
they are kernels no entry covers yet (for example the ones a prompt chunk read at depth launches). An entry you write with
the name of an existing one replaces it.

Commit the file with the lane tool's git, then `done`. You get no gates.
