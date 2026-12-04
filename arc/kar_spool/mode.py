"""Product mode, the default, or dev mode.

Product mode is how kar's driver runs in a lane's sandbox:
  - the ARC home, the run and the agent come only from the environment the sandbox started the driver with
    ($ARC_HOME, $ARC_RUN, $ARC_AGENT);
  - the verdict key is <ARC_HOME>/runs/<run>/keys/job_verdict.pub, on a read-only mount;
  - the launcher runs no backend but arc-spool.

Dev mode is for tests and development outside a sandbox. It is on when ARC_KAR_SPOOL_DEV=1 is in the driver's own
environment, which nothing the driver starts can change. It allows the home, run, agent and verify_key options, a key
folder that is read-only only by its permissions, and kar's other backends in the launcher.
"""
import os

ENV = "ARC_KAR_SPOOL_DEV"


def dev() -> bool:
    return os.environ.get(ENV) == "1"
