"""Compose components locally and opt into batching adjacent remote calls.

Run: python examples/remote/components.py
"""

import numpy as np

from unienv_interface.remote import RemoteClient, RemoteServer
from unienv_interface.world import WorldEnv
from demo import make_env


def main() -> None:
    with RemoteServer() as server:
        server.register_recursive("counter", make_env())  # also exposes counter/world and counter/node
        with RemoteClient.connect(server.listen("tcp://127.0.0.1:0")) as client:
            print("Resources:", sorted(client.resources))
            # Use client.env("counter") instead when no local component composition is needed.
            env = WorldEnv(client.world("counter/world"), client.node("counter/node"), remote_batching=True)
            env.reset()
            for _ in range(3):
                # set_next_action, two world steps (control 0.02 s / world 0.01 s), the
                # node's step hooks and the getters run in order in a single batch.
                observation, reward, *_ = env.step(np.ones(2, np.float32))
                print("Observation:", observation, "reward:", reward)


if __name__ == "__main__":
    main()
