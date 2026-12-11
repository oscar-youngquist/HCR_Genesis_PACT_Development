"""Compare Python wire encoding against the pinned official C++ header, offline."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
import numpy as np
from sysid.config import load_config
from sysid.adapters.z1_transport import SDK_REVISION, encode_command, decode_state

CPP = r'''
#include <cstddef>
#include <cstdio>
#include "unitree_arm_sdk/message/arm_common.h"
using namespace UNITREE_ARM;
static_assert(sizeof(SendCmd) == 147 && sizeof(RecvState) == 208, "packet ABI");
static_assert(sizeof(JointState) == 22 && sizeof(JointCmd) == 20, "joint ABI");
static_assert(offsetof(SendCmd, valueUnion) == 7, "command offset");
static_assert(offsetof(RecvState, jointState) == 6, "state offset");
static_assert(offsetof(RecvState, cartesianState) == 160, "posture offset");
static_assert(int(ArmFSMState::LOWCMD) == 16, "LOWCMD enum");
int main() {
    SendCmd cmd{};
    RecvState state{};
    cmd.head[0] = state.head[0] = 0xfe;
    cmd.head[1] = state.head[1] = 0xff;
    cmd.state = state.state = ArmFSMState::LOWCMD;
    for (int i = 0; i < 7; ++i) {
        auto &m = cmd.valueUnion.jointCmd[i];
        m.Pos = i < 6 ? 0.1 * i : 0;
        m.W = i < 6 ? -0.2 * i : 0;
        m.T = i < 6 ? 0.3 * i : 0;
        m.K_P = 40. / 25.6;
        m.K_W = .8 / .0128;
        auto &s = state.jointState[i];
        s.Pos = m.Pos; s.W = m.W; s.T = m.T;
        s.state[0].temperature = s.state[1].temperature = 20;
        s.state[0].error = 0x40;
    }
    fwrite(&cmd, sizeof(cmd), 1, stdout);
    fwrite(&state, sizeof(state), 1, stdout);
}
'''


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sdk-root", required=True, type=Path)
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    revision = subprocess.check_output(
        ["git", "-C", str(args.sdk_root), "rev-parse", "HEAD"], text=True).strip()
    if revision != SDK_REVISION:
        raise ValueError(f"Expected SDK {SDK_REVISION}; received {revision}")
    with tempfile.TemporaryDirectory(prefix="z1-abi-") as tmp:
        source, executable = Path(tmp) / "abi.cpp", Path(tmp) / "abi"
        source.write_text(CPP)
        subprocess.run(["g++", "-std=c++11", "-I", str(args.sdk_root / "include"),
                        str(source), "-o", str(executable)], check=True)
        binary = subprocess.check_output([str(executable)])
    c = load_config(ROOT / "sysid/configs/z1.json")
    command = dict(q_des=np.arange(6) * .1, dq_des=np.arange(6) * -.2,
                   tau_ff=np.arange(6) * .3, kp=np.full(6, 40.), kd=np.full(6, .8))
    wire, _ = encode_command(c, command)
    assert wire == binary[:147]
    state = decode_state(c, binary[147:], 1., 0)
    for a, b in (("q", "q_des"), ("dq", "dq_des"), ("tau_est", "tau_ff")):
        np.testing.assert_allclose(state[a], command[b], atol=1e-7)
    result = dict(sdk_revision=revision, command_bytes=147, state_bytes=208,
                  cpp_python_command_bytes_identical=True, cpp_state_decode_passed=True,
                  hardware_executed=False)
    if args.out:
        args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
