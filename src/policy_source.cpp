#include "policy_source.h"
#include "policy_source_script.h"

#include <cerrno>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <vector>
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>
#include <yaml-cpp/yaml.h>

extern char** environ;

namespace XBot::policy {

std::pair<std::string, std::string> resolve_policy_source(
    const std::string& source, const std::string& metadata)
{
    // Keep the existing explicit local-file path independent of Python.
    if(!metadata.empty() && std::filesystem::path(source).extension() == ".onnx"
       && !source.starts_with("http://") && !source.starts_with("https://"))
    {
        return {source, metadata};
    }

    int descriptors[2];
    if(pipe(descriptors) != 0)
    {
        throw std::runtime_error("Cannot create policy source pipe: " + std::string(strerror(errno)));
    }
    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_adddup2(&actions, descriptors[1], STDOUT_FILENO);
    posix_spawn_file_actions_addclose(&actions, descriptors[0]);
    posix_spawn_file_actions_addclose(&actions, descriptors[1]);
    const char* arguments[] = {"python3", "-c", policy_source_script, source.c_str(), metadata.c_str(), nullptr};
    pid_t pid;
    const int error = posix_spawnp(&pid, "python3", &actions, nullptr,
                                 const_cast<char**>(arguments), environ);
    posix_spawn_file_actions_destroy(&actions);
    close(descriptors[1]);
    if(error != 0)
    {
        close(descriptors[0]);
        throw std::runtime_error("Cannot start policy source resolver (requires python3): "
                                 + std::string(strerror(error)));
    }
    std::string result;
    char buffer[4096];
    ssize_t count;
    while((count = read(descriptors[0], buffer, sizeof(buffer))) != 0)
    {
        if(count > 0)
        {
            result.append(buffer, count);
        }
        else if(errno != EINTR)
        {
            break;
        }
    }
    close(descriptors[0]);
    int status;
    while(waitpid(pid, &status, 0) < 0)
    {
        if(errno != EINTR)
        {
            throw std::runtime_error("Cannot wait for policy source resolver");
        }
    }
    if(!WIFEXITED(status) || WEXITSTATUS(status) != 0)
    {
        throw std::runtime_error("Cannot resolve policy source; see resolver error above");
    }
    const auto paths = YAML::Load(result).as<std::vector<std::string>>();
    if(paths.size() != 2)
    {
        throw std::runtime_error("Invalid policy source resolver result");
    }
    return {paths[0], paths[1]};
}

}
