#include "policy_source.h"

#include <iostream>

int main(int argc, char** argv)
{
    try
    {
        const auto [model, metadata] = XBot::policy::resolve_policy_source(
            argv[1], argc > 2 ? argv[2] : "");
        std::cout << model << '\n' << metadata << '\n';
        return 0;
    }
    catch(const std::exception& error)
    {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
