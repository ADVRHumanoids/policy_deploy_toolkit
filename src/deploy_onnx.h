#ifndef XBOT2_DEPLOY_POLICY_DEPLOY_ONNX_H
#define XBOT2_DEPLOY_POLICY_DEPLOY_ONNX_H

#include <onnxruntime_cxx_api.h>

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "types.h"
#include "obs_term.h"
#include "action_term.h"
#include "command_term.h"
#include "sensor.h"

namespace XBot::policy {

class OnnxPolicy {

public:

// model_path accepts a local ONNX file, bundle directory, archive, or HTTP(S)
// archive URL. Empty model_metadata_path uses the bundle's deploy_metadata.yaml.
OnnxPolicy(std::string model_path,
           std::string model_metadata_path,
           std::string obs_group_override,
           RobotInfo robot_info,
           bool allow_missing_robot_joints = false);

PolicyInfo policyInfo() const;

const std::vector<CommandSpec>& command_specs() const;

const std::vector<SensorSpec>& sensor_specs() const;

const std::vector<PolicyTermSpec>& observation_specs() const;

const std::vector<PolicyTermSpec>& action_specs() const;

const std::vector<std::string>& recurrent_state_names() const;

std::map<std::string, Eigen::VectorXd> default_commands() const;

bool sanitize_command(const Inputs& inputs,
                      const std::string& name,
                      const Eigen::VectorXd& raw_command,
                      Eigen::VectorXd& sanitized_command,
                      std::string* reason = nullptr) const;

bool run(const Inputs& inputs, Outputs& outputs);

private:

struct TensorBuffer {
    std::string name;
    ONNXTensorElementDataType element_type;
    std::vector<int64_t> model_shape;
    std::vector<int64_t> shape;
    std::vector<float> buffer;
};

void init_onnxruntime();

static TensorBuffer _makeTensorBuffer(const char* name, const Ort::TypeInfo& type_info);
static void _printTensorInfo(const char* role, std::size_t index, const TensorBuffer& tensor);
static std::string _shapeToString(const std::vector<int64_t>& shape);
static const char* _tensorElementTypeName(ONNXTensorElementDataType type);
static std::vector<int64_t> _concreteShape(const std::vector<int64_t>& model_shape);
static std::size_t _elementCount(const std::vector<int64_t>& shape);
static std::size_t _findTensorIndex(const std::vector<TensorBuffer>& tensors, const std::string& name, const char* role);

void _refreshNamePointers();
void _identifyIoTensors();
void _fillInputBuffers(const Inputs& inputs, Outputs& outputs);
void _fillOutputs(const Inputs& inputs, Outputs& outputs);
void _updateRecurrentState();

std::string _model_path;
std::string _model_metadata_path;
Eigen::Affine3d _base_T_imu;

Ort::Env _env;
Ort::SessionOptions _session_options;
Ort::Session _session;
Ort::MemoryInfo _memory_info;

std::vector<TensorBuffer> _input_tensors;
std::vector<TensorBuffer> _output_tensors;
std::vector<const char*> _input_name_ptrs;
std::vector<const char*> _output_name_ptrs;
bool _initialized{false};

// Index of the observation input and action output among the (possibly recurrent) I/O tensors.
std::size_t _obs_input_index{0};
std::size_t _action_output_index{0};
// (input index, output index) pairs for recurrent state tensors (e.g. GRU/LSTM hidden state).
std::vector<std::pair<std::size_t, std::size_t>> _recurrent_state_pairs;
std::vector<std::string> _recurrent_state_names;

std::vector<std::unique_ptr<ObsTerm>> _obs_terms;
std::vector<std::unique_ptr<ActionTerm>> _action_terms;
std::vector<std::unique_ptr<CommandTerm>> _command_terms;
std::vector<CommandSpec> _command_specs;
std::vector<SensorSpec> _sensor_specs;
std::vector<PolicyTermSpec> _observation_specs;
std::vector<PolicyTermSpec> _action_specs;
PolicyInfo _policy_info;

};

}

#endif // XBOT2_DEPLOY_POLICY_DEPLOY_ONNX_H
