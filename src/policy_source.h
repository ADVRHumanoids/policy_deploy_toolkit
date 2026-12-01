#pragma once

#include <string>
#include <utility>

namespace XBot::policy {

// Resolve an HTTP(S) archive, local archive/directory, or ONNX file. An empty
// metadata path selects deploy_metadata.yaml from the bundle/beside the model.
std::pair<std::string, std::string> resolve_policy_source(
    const std::string& source, const std::string& metadata = "");

}
