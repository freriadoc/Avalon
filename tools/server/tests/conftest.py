import os
import pytest

# main caps the prompt cache by the RAM left after loading: it rewrites every negative --cache-ram, and any budget
# above the room left, down to what the machine happens to have free. Tests ask for budgets to drive eviction on
# purpose; a machine-scaled rewrite of them makes the tests flaky on a busy box, so pin the margin negative.
os.environ.setdefault("GGML_CUDA_MOE_ARENA_MARGIN_MB", "-1048576")
from filelock import FileLock
from utils import *


@pytest.fixture(scope="session", autouse=True)
def configure_worker_port(request):
    worker_id = getattr(request.config, "workerinput", {}).get("workerid", "master")
    worker_num = 0 if worker_id == "master" else int(worker_id[2:])
    port_base = int(os.environ.get("LLAMA_SERVER_TEST_PORT_BASE", "8080"))
    os.environ["PORT"] = str(port_base + worker_num * 10)


# ref: https://stackoverflow.com/questions/22627659/run-code-before-and-after-each-test-in-py-test
@pytest.fixture(autouse=True)
def stop_server_after_each_test():
    # do nothing before each test
    yield
    # stop all servers after each test
    instances = set(
        server_instances
    )  # copy the set to prevent 'Set changed size during iteration'
    for server in instances:
        server.stop()


@pytest.fixture(scope="session", autouse=True)
def load_server_presets(configure_worker_port, tmp_path_factory):
    # this will be run once per test session, before any tests

    # serialize model downloads across parallel workers.
    root_tmp_dir = tmp_path_factory.getbasetemp().parent
    with FileLock(str(root_tmp_dir / "load_all.lock")):
        ServerPreset.load_all()
