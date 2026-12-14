// API illustration only; supply real timestamped observations/history in host code.
#include <torch/script.h>
#include <iostream>
int main(int argc, char** argv) {
  if (argc != 2) { std::cerr << "usage: policy_example policy.pt\n"; return 1; }
  torch::InferenceMode guard;
  auto policy = torch::jit::load(argv[1]);
  policy.eval();
  auto opts = torch::TensorOptions().dtype(torch::kFloat32);
  auto obs = torch::zeros({1,57}, opts);
  auto history = torch::zeros({1,1140}, opts);
  auto previous_torque = torch::zeros({1,12}, opts);
  // Placeholder only: host must compute bounded PD+FF after delay selection
  // using initial interval q/dq, before the first QP solve.
  auto current_nominal = torch::zeros({1,12}, opts);
  auto output = policy.forward({obs,history}).toTuple()->elements();
  auto action = output[0].toTensor();
  auto physics = policy.get_method("physics")({output[1],output[2],previous_torque,current_nominal}).toTuple()->elements();
  std::cout << "Action: " << action << "\nGRF yaw N: " << physics[0].toTensor()
            << "\nQP wrench yaw N/Nm: " << physics[2].toTensor() << '\n';
  // Hold decoder outputs for 20 ms. Native mechanics/QP/actuation runs each 5 ms.
}
