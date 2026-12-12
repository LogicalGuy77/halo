from halo.entrypoints.script import with_distributed_teardown
from projects.vloc_defender.env.halo_vloc_env import register_vloc_environment
from scripts.training.grpo.environmental import main

register_vloc_environment()

if __name__ == "__main__":
    with_distributed_teardown(main)()
